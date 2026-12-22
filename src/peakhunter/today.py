"""Today's call: should this plant curtail?

Everything else in this repository is a backtest. This is the part a plant
could actually run at eight in the morning. It pulls three live feeds from the
IESO, combines them with the fitted history, and returns a decision with the
numbers behind it:

* the **ICI Peak Tracker** — the official peaks set so far this base period,
  which is the bar a new day has to clear;
* the **Adequacy report** — the IESO's own hourly Ontario demand forecast for
  the target date, used in preference to anything derived from weather here,
  because it is the operator's own number and it is what the market reacts to;
* the **ICI Ontario Demand** series — the realised peaks so far.

The probability and the threshold come from the same code the backtest uses,
so the recommendation here is the one the backtest scored.

    python -m peakhunter.today --budget-remaining 3 --curtailable-mw 5
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import re
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import requests

from . import config as C
from .build import ontario_holidays
from .policies import RISK_MONTHS
from .dp import ProbabilityClimatology, marginal_value_table, thresholds_from_table
from .probability import TOP_K_DAYS, MonthClimatology, top_k_probability

PEAK_TRACKER_URL = (
    "https://reports-public.ieso.ca/public/ICIPeakTracker/PUB_ICIPeakTracker.xml"
)
ADEQUACY_URL = (
    "https://reports-public.ieso.ca/public/Adequacy3/PUB_Adequacy3_{date}.xml"
)
_CA = os.environ.get("REQUESTS_CA_BUNDLE") or True
_HEADERS = {"User-Agent": "peak-hunter/1.0 (public-data research)"}


def _fetch(url: str, timeout: int = 60) -> bytes | None:
    try:
        r = requests.get(url, headers=_HEADERS, timeout=timeout, verify=_CA)
    except requests.RequestException:
        return None
    return r.content if r.status_code == 200 and len(r.content) > 500 else None


def _ns(root: ET.Element) -> str:
    m = re.match(r"\{(.*)\}", root.tag)
    return "{" + m.group(1) + "}" if m else ""


def fetch_peak_tracker() -> pd.DataFrame:
    """The IESO's official peaks so far in the live base period."""
    raw = _fetch(PEAK_TRACKER_URL)
    if raw is None:
        return pd.DataFrame()
    root = ET.fromstring(raw)
    n = _ns(root)
    rows = []
    for ds in root.iter(f"{n}dataset"):
        if ds.get("datapointName") != "TOP_ONTARIO_DEMAND":
            continue
        for dp in ds.iter(f"{n}datapoint"):
            d = dp.findtext(f".//{n}deliveryDate")
            h = dp.findtext(f".//{n}deliveryHour")
            v = dp.findtext(f"{n}value")
            s = dp.findtext(f"{n}status") or ""
            if not d or not v:
                continue
            mw = float(v)
            if mw <= 0:
                continue
            rows.append({"date": pd.Timestamp(d), "hour_ending": int(h),
                         "mw": mw, "status": s.strip()})
    return (
        pd.DataFrame(rows).sort_values("mw", ascending=False).reset_index(drop=True)
    )


def fetch_forecast_peak(target: dt.date) -> dict:
    """The IESO's own forecast peak for ``target``, from the Adequacy report."""
    raw = _fetch(ADEQUACY_URL.format(date=target.strftime("%Y%m%d")))
    if raw is None:
        return {}
    root = ET.fromstring(raw)
    n = _ns(root)
    fod = root.find(
        f".//{n}ForecastDemand/{n}OntarioDemand/{n}ForecastOntDemand"
    )
    if fod is None:
        return {}
    pairs = []
    for d in fod.findall(f"{n}Demand"):
        h = d.findtext(f"{n}DeliveryHour")
        mw = d.findtext(f"{n}EnergyMW")
        if h and mw:
            pairs.append((int(h), float(mw)))
    if not pairs:
        return {}
    hour, peak = max(pairs, key=lambda t: t[1])
    return {
        "delivery_date": root.findtext(f".//{n}DeliveryDate"),
        "peak_mw": peak,
        "peak_hour_ending": hour,
        "profile": pairs,
    }


def _risk_days_remaining(today: dt.date) -> np.ndarray:
    """Months of the at-risk workdays left in this base period."""
    y = today.year if today.month >= 5 else today.year - 1
    end = dt.date(y + 1, 4, 30)
    days = pd.date_range(today + dt.timedelta(days=1), end, freq="D")
    # Same definition as the backtest: workdays (no weekends, no holidays) in
    # the risk months.
    hol = ontario_holidays(range(y, y + 2))
    workday = (days.dayofweek < 5) & ~pd.Index(days.date).isin(hol)
    risk = days[days.month.isin(RISK_MONTHS) & workday]
    return risk.month.to_numpy()


def assess(
    target: dt.date,
    budget_remaining: int,
    curtailable_mw: float,
    cost_per_event: float,
) -> dict:
    daily = pd.read_parquet(C.PROCESSED / "daily.parquet")
    scores = pd.read_csv(C.PROCESSED / "model_scores.csv")
    sigma = float(scores["rmse_mw"].tail(5).mean())

    bp_year = target.year if target.month >= 5 else target.year - 1
    bp = f"{bp_year}-{str(bp_year + 1)[2:]}"

    tracker = fetch_peak_tracker()
    fc = fetch_forecast_peak(target)
    if not fc:
        return {"error": "IESO adequacy forecast unavailable for that date"}

    peaks_seen = (
        tracker["mw"].to_numpy(dtype=float) if not tracker.empty else np.array([])
    )
    remaining = _risk_days_remaining(target)
    clim = MonthClimatology(daily, before=bp if bp in set(daily["base_period"]) else
                            sorted(daily["base_period"].unique())[-1])

    p = top_k_probability(
        y_pred=fc["peak_mw"],
        sigma=sigma,
        peaks_seen=peaks_seen,
        remaining_months=remaining,
        clim=clim,
        k=TOP_K_DAYS,
    )

    # Option value of holding the alarm, from the same backward induction the
    # backtest uses.
    theta = np.nan
    try:
        dec = pd.read_parquet(C.PROCESSED / "decisions.parquet")
        pclim = ProbabilityClimatology(dec, before="9999", at_risk=None)
        if pclim.is_fitted and budget_remaining > 0 and remaining.size:
            V = marginal_value_table(remaining, pclim, budget_remaining)
            theta = float(thresholds_from_table(V)[budget_remaining, 0])
    except (FileNotFoundError, OSError, ValueError):
        pass

    mean_peak = float(peaks_seen[:5].mean()) if peaks_seen.size >= 5 else 23_000.0
    from .economics import class_a_ga_pool, pool_for_base_period, saving_per_captured_hour

    pool = pool_for_base_period(class_a_ga_pool(), bp)
    per_hour = saving_per_captured_hour(curtailable_mw, mean_peak, pool)
    break_even = cost_per_event / per_hour
    bar = max(break_even, theta) if np.isfinite(theta) else break_even

    return {
        "target": target,
        "base_period": bp,
        "forecast_peak_mw": fc["peak_mw"],
        "forecast_hour": fc["peak_hour_ending"],
        "sigma_mw": sigma,
        "n_peaks_set": int(peaks_seen.size),
        "bar_5th_mw": float(peaks_seen[4]) if peaks_seen.size >= 5 else np.nan,
        "top_peak_mw": float(peaks_seen[0]) if peaks_seen.size else np.nan,
        "p_top_k": p,
        "break_even_p": break_even,
        "option_value": theta,
        "threshold": bar,
        "expected_value_cad": p * per_hour - cost_per_event,
        "saving_if_captured_cad": per_hour,
        "risk_days_remaining": int(remaining.size),
        "call": bool(p >= bar),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--date", default=None,
                    help="target date, YYYY-MM-DD (default: tomorrow)")
    ap.add_argument("--budget-remaining", type=int, default=3)
    ap.add_argument("--curtailable-mw", type=float,
                    default=C.DEFAULT_COSTS.curtailable_mw)
    ap.add_argument("--cost-per-event", type=float,
                    default=C.DEFAULT_COSTS.cost_per_event)
    a = ap.parse_args(argv)

    target = (
        dt.date.fromisoformat(a.date)
        if a.date
        else dt.date.today() + dt.timedelta(days=1)
    )
    r = assess(target, a.budget_remaining, a.curtailable_mw, a.cost_per_event)
    if "error" in r:
        print(f"peak-hunter: {r['error']}", file=sys.stderr)
        return 1

    w = 34
    print(f"\n  PEAK HUNTER — {target:%A %d %B %Y}")
    print(f"  base period {r['base_period']} · "
          f"{r['risk_days_remaining']} at-risk days remain\n")
    rows = [
        ("IESO forecast peak", f"{r['forecast_peak_mw']:,.0f} MW "
                               f"at HE{r['forecast_hour']}"),
        ("model uncertainty", f"± {r['sigma_mw']:,.0f} MW"),
        ("peaks already set", f"{r['n_peaks_set']}"),
        ("current 5th-highest", f"{r['bar_5th_mw']:,.0f} MW"
                                if np.isfinite(r["bar_5th_mw"]) else "—"),
        ("gap to the bar", f"{r['forecast_peak_mw'] - r['bar_5th_mw']:+,.0f} MW"
                           if np.isfinite(r["bar_5th_mw"]) else "—"),
    ]
    for k, v in rows:
        print(f"  {k:<{w}}{v}")
    print()
    print(f"  {'P(today finishes top five)':<{w}}{r['p_top_k']:.1%}")
    print(f"  {'break-even probability':<{w}}{r['break_even_p']:.1%}")
    if np.isfinite(r["option_value"]):
        print(f"  {'option value of the alarm':<{w}}{r['option_value']:.1%}")
    print(f"  {'threshold to beat':<{w}}{r['threshold']:.1%}")
    print(f"  {'value if captured':<{w}}${r['saving_if_captured_cad']:,.0f}")
    print(f"  {'expected value of calling':<{w}}${r['expected_value_cad']:,.0f}")
    print()
    verdict = "CURTAIL" if r["call"] else "DO NOT CURTAIL"
    print(f"  >>> {verdict}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
