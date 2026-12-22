"""Reconstruct the ICI ground truth: the five peak hours of each base period.

The selection rule
------------------
The IESO ranks the base period's hours by Ontario demand and takes the top
five — but **at most one hour per calendar day**. That restriction is not
stated in the ICI backgrounder, and missing it is easy: ranking raw hours puts
most of the "top five" on a single scorching afternoon, because the hours
either side of a daily peak are nearly as large. Ranking *days* instead
reproduces the IESO's published results exactly.

This module is validated against the IESO's own published peaks
(``tests/fixtures/ieso_official_peaks.csv``) covering base periods 2024-25,
2025-26 and the live 2026-27 tracker, using the official ICI Ontario Demand
series.

Why it matters
--------------
Under the correct rule the five peak hours fall on five *different* days, every
year, by construction. A plant needs five correct calls, not two. An analysis
that misses this materially understates the difficulty.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

TOP_N = 5

#: Months holding 114 of the 115 top-five hours in the record (the one
#: exception fell on 30 May 2006). No hour in these months may be missing.
RISK_MONTHS = (6, 7, 8, 9, 12, 1, 2)

#: Tolerance for isolated missing hours outside the risk months.
MAX_MISSING_HOURS = 24

OFFICIAL_FIXTURE = (
    Path(__file__).resolve().parents[2]
    / "tests" / "fixtures" / "ieso_official_peaks.csv"
)

PEAK_COL = "peak_series_mw"


def load_panels() -> tuple[pd.DataFrame, pd.DataFrame]:
    hourly = pd.read_parquet(C.PROCESSED / "hourly.parquet")
    daily = pd.read_parquet(C.PROCESSED / "daily.parquet")
    return hourly, daily


def complete_base_periods(hourly: pd.DataFrame) -> list[str]:
    """Base periods usable for ground truth.

    A base period qualifies when it spans 1 May - 30 April, has every hour of
    the risk months, and is missing no more than ``MAX_MISSING_HOURS``
    elsewhere.
    """
    out = []
    for bp, g in hourly.groupby("base_period"):
        y = int(bp.split("-")[0])
        want_start = pd.Timestamp(year=y, month=5, day=1)
        want_end = pd.Timestamp(year=y + 1, month=4, day=30, hour=23)
        if g["ts"].min() > want_start + pd.Timedelta(days=1):
            continue
        if g["ts"].max() < want_end:
            continue
        expected = pd.date_range(want_start, want_end, freq="h")
        missing = expected.difference(pd.DatetimeIndex(g["ts"]))
        if len(missing) > MAX_MISSING_HOURS:
            continue
        if missing.month.isin(RISK_MONTHS).any():
            continue
        out.append(bp)
    return sorted(out)


def daily_peaks(hourly: pd.DataFrame) -> pd.DataFrame:
    """One row per calendar day: that day's single highest hour.

    This is the IESO's unit of competition. Everything downstream ranks these.
    """
    h = hourly.dropna(subset=[PEAK_COL])
    idx = h.groupby(["base_period", "date"])[PEAK_COL].idxmax()
    cols = [
        "ts", "base_period", "date", "hour_ending", PEAK_COL,
        "ontario_demand_mw", "temp_c", "humidex", "peak_series_is_official",
    ]
    keep = [c for c in cols if c in h.columns]
    return h.loc[idx, keep].sort_values(["base_period", "date"]).reset_index(
        drop=True
    )


def top_hours(
    hourly: pd.DataFrame, n: int = TOP_N, restrict_complete: bool = True
) -> pd.DataFrame:
    """The base period's n peak hours, at most one per calendar day."""
    if restrict_complete:
        bps = complete_base_periods(hourly)
        hourly = hourly[hourly["base_period"].isin(bps)]
    dp = daily_peaks(hourly)
    ranked = (
        dp.sort_values(PEAK_COL, ascending=False)
        .groupby("base_period", sort=True)
        .head(n)
        .copy()
    )
    ranked["rank"] = (
        ranked.groupby("base_period")[PEAK_COL]
        .rank(ascending=False, method="first")
        .astype(int)
    )
    return ranked.sort_values(["base_period", "rank"]).reset_index(drop=True)


def margin_table(hourly: pd.DataFrame, n: int = TOP_N, deep: int = 60) -> pd.DataFrame:
    """How close the near-miss *days* are to making the top five.

    With one hour per day, the contest is between days. ``margin_5_6_mw`` is
    the gap between the fifth and sixth highest day of the base period.
    """
    bps = complete_base_periods(hourly)
    dp = daily_peaks(hourly[hourly["base_period"].isin(bps)])
    rows = []
    for bp, g in dp.groupby("base_period"):
        g = g.nlargest(deep, PEAK_COL).reset_index(drop=True)
        if len(g) <= n:
            continue
        fifth = g.loc[n - 1, PEAK_COL]
        sixth = g.loc[n, PEAK_COL]
        beyond = g.loc[n:, PEAK_COL]
        rows.append(
            {
                "base_period": bp,
                "peak_1_mw": g.loc[0, PEAK_COL],
                "peak_5_mw": fifth,
                "peak_6_mw": sixth,
                "margin_5_6_mw": fifth - sixth,
                "margin_5_6_pct": 100 * (fifth - sixth) / fifth,
                "spread_1_5_mw": g.loc[0, PEAK_COL] - fifth,
                "days_within_100mw": int((beyond >= fifth - 100).sum()),
                "days_within_250mw": int((beyond >= fifth - 250).sum()),
                "days_within_500mw": int((beyond >= fifth - 500).sum()),
                "mean_top5_mw": g.loc[: n - 1, PEAK_COL].mean(),
            }
        )
    return pd.DataFrame(rows)


def peak_days(hourly: pd.DataFrame, n: int = TOP_N) -> pd.DataFrame:
    """The calendar days holding a top-n hour. Exactly n per base period."""
    th = top_hours(hourly, n)
    return (
        th.assign(peaks_on_day=1)
        .rename(columns={"hour_ending": "peak_hour"})[
            ["base_period", "date", "rank", "peak_hour", "peaks_on_day", PEAK_COL]
        ]
        .rename(columns={PEAK_COL: "day_peak_mw"})
        .sort_values(["base_period", "rank"])
        .reset_index(drop=True)
    )


def validate_against_official(
    hourly: pd.DataFrame, fixture: Path = OFFICIAL_FIXTURE
) -> pd.DataFrame:
    """Compare the reconstruction with the IESO's own published peaks.

    Returns one row per base period in the fixture with set, order and
    date-only agreement. The date-only column matters most operationally: a
    plant curtails across a window of hours, so identifying the right *day* is
    the decision that pays.
    """
    if not fixture.exists():
        return pd.DataFrame()
    off = pd.read_csv(fixture, parse_dates=["date"])
    rows = []
    for bp, o in off.groupby("base_period"):
        o = o.sort_values("rank")
        n = len(o)
        sub = hourly[hourly["base_period"] == bp]
        if sub.empty:
            continue
        dp = daily_peaks(sub).nlargest(n, PEAK_COL)
        mine = [(r.ts.date(), int(r.hour_ending)) for r in dp.itertuples()]
        theirs = [(r.date.date(), int(r.hour_ending)) for r in o.itertuples()]
        rows.append(
            {
                "base_period": bp,
                "n_official": n,
                "set_match": len(set(mine) & set(theirs)),
                "order_match": sum(a == b for a, b in zip(mine, theirs)),
                "date_match": len({d for d, _ in mine} & {d for d, _ in theirs}),
                "official_series": bool(
                    sub["peak_series_is_official"].any()
                ),
                "source": o["source"].iloc[0],
            }
        )
    return pd.DataFrame(rows)


def characterise(hourly: pd.DataFrame, n: int = TOP_N) -> dict:
    """Headline facts about where and when the peaks fall."""
    th = top_hours(hourly, n)
    in_window = th["hour_ending"].isin(C.CURTAILMENT_WINDOW)
    per_bp_days = th.groupby("base_period")["date"].nunique()
    return {
        "n_base_periods": th["base_period"].nunique(),
        "n_peak_hours": len(th),
        "month_counts": th["ts"].dt.month.value_counts().sort_index().to_dict(),
        "hour_counts": th["hour_ending"].value_counts().sort_index().to_dict(),
        "share_in_curtailment_window": float(in_window.mean()),
        "share_summer_jun_sep": float(th["ts"].dt.month.isin([6, 7, 8, 9]).mean()),
        "share_workday": float((th["ts"].dt.dayofweek < 5).mean()),
        "distinct_days_per_bp": float(per_bp_days.mean()),
        "mean_temp_at_peak": float(th["temp_c"].mean()),
        "min_temp_at_peak": float(th["temp_c"].min()),
    }


def main() -> None:
    hourly, _ = load_panels()
    th = top_hours(hourly)
    mt = margin_table(hourly)
    pdays = peak_days(hourly)
    val = validate_against_official(hourly)

    th.to_csv(C.PROCESSED / "top5_hours.csv", index=False)
    mt.to_csv(C.PROCESSED / "margins.csv", index=False)
    pdays.to_csv(C.PROCESSED / "peak_days.csv", index=False)
    val.to_csv(C.PROCESSED / "official_validation.csv", index=False)

    print("=== validation against IESO's published peaks ===")
    if val.empty:
        print("  (fixture missing)")
    else:
        for r in val.itertuples():
            print(f"  {r.base_period}: {r.set_match}/{r.n_official} set, "
                  f"{r.order_match}/{r.n_official} order, "
                  f"{r.date_match}/{r.n_official} dates"
                  f"  [{'official' if r.official_series else 'fallback'} series]")
        tot = val["n_official"].sum()
        print(f"  TOTAL: {val['order_match'].sum()}/{tot} exact, "
              f"{val['date_match'].sum()}/{tot} dates")

    facts = characterise(hourly)
    print(f"\ncomplete base periods: {facts['n_base_periods']}")
    print(f"month of peak hours  : {facts['month_counts']}")
    print(f"in 15-20h window     : {facts['share_in_curtailment_window']:.1%}")
    print(f"on a workday         : {facts['share_workday']:.1%}")
    print(f"distinct days per bp : {facts['distinct_days_per_bp']:.2f}")
    print(f"temp at peak (mean)  : {facts['mean_temp_at_peak']:.1f} C")
    print(f"\nmedian 5-6 DAY margin: {mt['margin_5_6_mw'].median():,.0f} MW "
          f"({mt['margin_5_6_pct'].median():.2f}%)")
    print(f"median days within 250 MW of 5th: "
          f"{mt['days_within_250mw'].median():.0f}")
    print(f"median days within 500 MW of 5th: "
          f"{mt['days_within_500mw'].median():.0f}")


if __name__ == "__main__":
    main()
