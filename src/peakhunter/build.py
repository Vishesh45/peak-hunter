"""Turn raw downloads into one tidy hourly panel and one daily panel.

Timebase note
-------------
IESO hourly reports are published in Eastern Standard Time with no daylight
saving shift: every day has exactly 24 hour-ending labels (1..24) and a leap
year has 8,784 rows. ECCC bulk hourly data is published in Local Standard
Time, which is also EST year-round for Ontario. The two sources therefore
share a timebase and join without a DST correction, which is verified in
``tests/test_timebase.py``.
"""
from __future__ import annotations

import datetime as dt
import glob
import re
from pathlib import Path

import numpy as np
import pandas as pd
from dateutil.easter import easter

from . import config as C

# --------------------------------------------------------------------------
# IESO
# --------------------------------------------------------------------------


def _read_ieso_csv(path: Path) -> pd.DataFrame:
    """Read an IESO yearly report, skipping its ``\\\\``-prefixed preamble."""
    with path.open("r", encoding="utf-8-sig", errors="replace") as fh:
        lines = fh.readlines()
    header_idx = next(
        i for i, ln in enumerate(lines) if ln.lstrip().lower().startswith("date,")
    )
    from io import StringIO

    return pd.read_csv(StringIO("".join(lines[header_idx:])))


def load_demand() -> pd.DataFrame:
    """Hourly Ontario and market demand, EST, across all downloaded years."""
    frames = []
    for path in sorted(C.RAW_IESO.glob("demand_*.csv")):
        df = _read_ieso_csv(path)
        df.columns = [c.strip() for c in df.columns]
        ren = {
            "Ontario Demand": "ontario_demand_mw",
            "Market Demand": "market_demand_mw",
        }
        df = df.rename(columns=ren)
        keep = ["Date", "Hour"] + [c for c in ren.values() if c in df.columns]
        frames.append(df[keep])
    out = pd.concat(frames, ignore_index=True)
    out["Hour"] = pd.to_numeric(out["Hour"], errors="coerce")
    out = out.dropna(subset=["Hour"])
    # Hour is hour-ending 1..24; hour-beginning timestamp is Hour - 1.
    out["ts"] = pd.to_datetime(out["Date"], errors="coerce") + pd.to_timedelta(
        out["Hour"].astype(int) - 1, unit="h"
    )
    out = out.dropna(subset=["ts"])
    for col in ("ontario_demand_mw", "market_demand_mw"):
        if col in out:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    out["hour_ending"] = out["Hour"].astype(int)
    out = (
        out[["ts", "hour_ending", "ontario_demand_mw", "market_demand_mw"]]
        .dropna(subset=["ontario_demand_mw"])
        .drop_duplicates(subset="ts")
        .sort_values("ts")
        .reset_index(drop=True)
    )
    return out


def load_prices() -> pd.DataFrame:
    """Hourly Ontario Energy Price (HOEP), EST."""
    frames = []
    for path in sorted(C.RAW_IESO.glob("hoep_*.csv")):
        df = _read_ieso_csv(path)
        df.columns = [c.strip() for c in df.columns]
        if "HOEP" not in df.columns:
            continue
        df["Hour"] = pd.to_numeric(df["Hour"], errors="coerce")
        df = df.dropna(subset=["Hour"])
        df["ts"] = pd.to_datetime(df["Date"], errors="coerce") + pd.to_timedelta(
            df["Hour"].astype(int) - 1, unit="h"
        )
        df["hoep_cad_mwh"] = pd.to_numeric(df["HOEP"], errors="coerce")
        frames.append(df[["ts", "hoep_cad_mwh"]].dropna(subset=["ts"]))
    if not frames:
        return pd.DataFrame(columns=["ts", "hoep_cad_mwh"])
    return (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates(subset="ts")
        .sort_values("ts")
        .reset_index(drop=True)
    )


def load_ici_demand() -> pd.DataFrame:
    """IESO's ICI Ontario Demand series: the authoritative peak-setting basis.

    This is the series the IESO ranks to determine a base period's five peak
    hours. Published from the 2022-23 base period onward.

    Empirically it is the *same* series as the Hourly Demand Report: across
    40,424 overlapping hours the median absolute difference is 0.0 MW. The ICI
    file is used in preference anyway, because it is the one the IESO names as
    the peak-setting basis, and earlier base periods fall back to the Hourly
    Demand Report with no loss.

    The file does carry occasional publishing artefacts. In the files to date,
    7 of 40,424 hours disagree with the Hourly Demand Report by more than 2%:
    four report almost exactly half the true demand, three are 8% to 35% low,
    and four of the seven sit next to an hour missing from the file. A halved
    value looks like a partial-interval average divided by a full hour's worth
    of intervals. ``_guard_ici_series`` discards every such hour.
    """
    frames = []
    for path in sorted(C.RAW_IESO.glob("icidemand_*.csv")):
        try:
            df = _read_ieso_csv(path)
        except StopIteration:
            continue
        df.columns = [c.strip() for c in df.columns]
        if "Ontario Demand" not in df.columns:
            continue
        df["Hour"] = pd.to_numeric(df["Hour"], errors="coerce")
        df = df.dropna(subset=["Hour"])
        df["ts"] = pd.to_datetime(df["Date"], errors="coerce") + pd.to_timedelta(
            df["Hour"].astype(int) - 1, unit="h"
        )
        df["ici_demand_mw"] = pd.to_numeric(df["Ontario Demand"], errors="coerce")
        frames.append(df[["ts", "ici_demand_mw"]].dropna(subset=["ts"]))
    if not frames:
        return pd.DataFrame(columns=["ts", "ici_demand_mw"])
    return (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates(subset="ts")
        .sort_values("ts")
        .reset_index(drop=True)
    )


# --------------------------------------------------------------------------
# ECCC weather
# --------------------------------------------------------------------------
_TEMP_RE = re.compile(r"^Temp \(")
_RH_RE = re.compile(r"^Rel Hum")


def load_weather() -> pd.DataFrame:
    """Population-weighted Ontario temperature and humidity, hourly, EST.

    Each station-month file is reduced to temperature and relative humidity,
    then stations are combined with 2021 Census CMA population weights. The
    weights are renormalised hour by hour over the stations actually
    reporting, so a station outage shifts weight rather than creating a gap.
    """
    weights = {s.name: s.weight for s in C.STATIONS}
    frames = []
    skipped: list[str] = []
    for path in sorted(C.RAW_WEATHER.glob("*.csv")):
        station = path.name.split("_")[0]
        try:
            df = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
        except Exception:
            skipped.append(path.name)
            continue
        cols = {c.strip(): c for c in df.columns}
        ts_col = next((cols[c] for c in cols if c.startswith("Date/Time")), None)
        t_col = next((cols[c] for c in cols if _TEMP_RE.match(c)), None)
        rh_col = next((cols[c] for c in cols if _RH_RE.match(c)), None)
        if not ts_col or not t_col:
            skipped.append(path.name)
            continue
        sub = pd.DataFrame(
            {
                "ts": pd.to_datetime(df[ts_col], errors="coerce"),
                "temp_c": pd.to_numeric(df[t_col], errors="coerce"),
                "rh_pct": pd.to_numeric(df[rh_col], errors="coerce")
                if rh_col
                else np.nan,
                "station": station,
            }
        ).dropna(subset=["ts", "temp_c"])
        frames.append(sub)

    # A file that cannot be read, or lacks the columns, is skipped - but never
    # silently: a skipped station-month looks exactly like a station outage.
    if skipped:
        print(f"  WARNING: {len(skipped)} weather file(s) skipped (unreadable or "
              f"missing columns): {', '.join(skipped[:10])}"
              f"{' ...' if len(skipped) > 10 else ''}")
    if not frames:
        raise RuntimeError("no weather files parsed; run peakhunter.download first")

    long = pd.concat(frames, ignore_index=True).drop_duplicates(
        subset=["ts", "station"]
    )

    temp = long.pivot(index="ts", columns="station", values="temp_c").sort_index()
    rh = (
        long.pivot(index="ts", columns="station", values="rh_pct")
        .reindex(index=temp.index, columns=temp.columns)
    )
    w = np.array([weights.get(c, 0.0) for c in temp.columns], dtype=float)

    def _wmean(df: pd.DataFrame) -> np.ndarray:
        """Population-weighted mean, renormalised over reporting stations."""
        vals = df.to_numpy(dtype=float)
        mask = ~np.isnan(vals)
        num = np.nansum(np.where(mask, vals, 0.0) * w, axis=1)
        den = (mask * w).sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(den > 0, num / den, np.nan)

    return pd.DataFrame(
        {
            "ts": temp.index,
            "temp_c": _wmean(temp),
            "rh_pct": _wmean(rh),
            "n_stations": (~temp.isna()).sum(axis=1).to_numpy(),
        }
    ).reset_index(drop=True)


ICI_GUARD_TOLERANCE = 0.02
"""Relative disagreement with the Hourly Demand Report above which an ICI
value is treated as a publishing artefact and discarded. The two series are
otherwise identical to the MW, so a 2% band is generous."""


def _guard_ici_series(ici: pd.Series, reference: pd.Series) -> pd.Series:
    """Discard ICI values that contradict the Hourly Demand Report.

    Silent corruption is worse than a gap: a halved value at an afternoon hour
    changes which hour a day's peak falls on, and therefore the reconstructed
    ground truth. Discarded hours become gaps. In a base period ranked on the
    ICI series they stay gaps, exactly like the hours the IESO never published
    (see ``_choose_peak_series``); only a day missing altogether falls back to
    the Hourly Demand Report.
    """
    rel = (ici - reference).abs() / reference.replace(0, np.nan)
    bad = rel > ICI_GUARD_TOLERANCE
    n = int(bad.sum())
    if n:
        print(f"  ICI guard: discarded {n} artefact hours "
              f"({n / max(ici.notna().sum(), 1):.4%} of published values)")
    return ici.mask(bad)


#: A base period is ranked on the official ICI series once that series covers
#: this share of its hours. Below it, the Hourly Demand Report is used
#: throughout. Mixing the two inside one base period would rank hours against
#: a yardstick that changes partway through the contest.
OFFICIAL_COVERAGE_THRESHOLD = 0.90


def _choose_peak_series(panel: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Pick, per base period, the series the IESO would have ranked.

    Where the IESO publishes its ICI Ontario Demand series, that series is
    ranked exactly as published, gaps included. This matters: on 24 July 2025
    the IESO's own file is missing hour 19 and carries artefacts at hours 18
    and 20, and the IESO's published peak for that day is hour 17 — the
    highest hour present in their data, not the highest hour that actually
    occurred. Substituting the Hourly Demand Report would "correct" their
    data and produce a different answer from the one they settled on. Since
    the object is to anticipate the IESO's determination rather than to
    reconstruct physical demand, their series wins where it exists.
    """
    coverage = panel.groupby("base_period")["ici_demand_mw"].transform(
        lambda s: s.notna().mean()
    )
    official_bp = coverage >= OFFICIAL_COVERAGE_THRESHOLD

    # Within an official base period, keep the IESO's values and their gaps.
    series = panel["ici_demand_mw"].where(official_bp, panel["ontario_demand_mw"])

    # One exception: a day absent from the IESO file altogether is a
    # publication gap, not a statement that the day had no demand. Dropping it
    # would remove the day from contention entirely, so it falls back.
    day_has_any = panel.groupby(["base_period", "date"])["ici_demand_mw"].transform(
        lambda s: s.notna().any()
    )
    blank_day = official_bp & ~day_has_any
    n_blank = int(blank_day.groupby(panel["date"]).any().sum())
    if n_blank:
        print(f"  ICI series: {n_blank} day(s) absent from the IESO file; "
              f"fell back to the Hourly Demand Report for those days")
    series = series.where(~blank_day, panel["ontario_demand_mw"])
    return series, official_bp & ~blank_day


def humidex(temp_c: pd.Series, rh_pct: pd.Series) -> pd.Series:
    """Environment Canada humidex from temperature and relative humidity."""
    rh = rh_pct.clip(lower=1, upper=100) / 100.0
    # August-Roche-Magnus saturation vapour pressure, hPa
    es = 6.112 * np.exp(17.67 * temp_c / (temp_c + 243.5))
    e = rh * es
    return temp_c + 0.5555 * (e - 10.0)


# --------------------------------------------------------------------------
# Panels
# --------------------------------------------------------------------------


def build_hourly() -> pd.DataFrame:
    """Join demand, price and weather into one hourly panel."""
    dem = load_demand()
    wx = load_weather()
    px = load_prices()
    ici = load_ici_demand()
    panel = dem.merge(wx, on="ts", how="left")
    if not ici.empty:
        panel = panel.merge(ici, on="ts", how="left")
    else:
        panel["ici_demand_mw"] = np.nan
    if not px.empty:
        panel = panel.merge(px, on="ts", how="left")
    else:
        panel["hoep_cad_mwh"] = np.nan

    # Short weather gaps are interpolated; anything longer stays missing so a
    # reader can see it rather than having it quietly filled.
    for col in ("temp_c", "rh_pct"):
        panel[col] = panel[col].interpolate(limit=3, limit_direction="both")
    panel["humidex"] = humidex(panel["temp_c"], panel["rh_pct"])
    # The series the IESO actually ranks, where published; otherwise the
    # Hourly Demand Report. One column so every downstream step is unambiguous.
    panel["ici_demand_mw"] = _guard_ici_series(
        panel["ici_demand_mw"], panel["ontario_demand_mw"]
    )
    panel["date"] = panel["ts"].dt.normalize()
    panel["base_period"] = base_period_of(panel["ts"])
    panel["peak_series_mw"], panel["peak_series_is_official"] = _choose_peak_series(
        panel
    )
    return panel


def base_period_of(ts: pd.Series) -> pd.Series:
    """Label each timestamp with its IESO base period, e.g. ``2024-25``.

    A base period runs 1 May of year Y to 30 April of year Y+1.
    """
    y = ts.dt.year
    start_year = np.where(ts.dt.month >= 5, y, y - 1)
    return pd.Series(
        [f"{a}-{str(a + 1)[2:]}" for a in start_year], index=ts.index, dtype="object"
    )


# Days off that suppress industrial load: Ontario's nine public holidays under
# the Employment Standards Act, plus the Civic Holiday, which is not one of
# them but which most employers observe. Good Friday and the weekend
# substitutes were missing before 14 December 2026; adding them moved the
# backtest (see README, Cleaning decisions).
def ontario_holidays(years: range | list[int]) -> set[dt.date]:
    out: set[dt.date] = set()
    for y in years:
        out |= {
            dt.date(y, 1, 1),
            dt.date(y, 7, 1),
            dt.date(y, 12, 25),
            dt.date(y, 12, 26),
        }
        # Family Day: 3rd Monday of February, a public holiday since 2008
        if y >= 2008:
            out.add(_nth_weekday(y, 2, 0, 3))
        # Victoria Day: Monday on or before 24 May
        d = dt.date(y, 5, 24)
        out.add(d - dt.timedelta(days=(d.weekday() - 0) % 7))
        # Civic Holiday: 1st Monday of August
        out.add(_nth_weekday(y, 8, 0, 1))
        # Labour Day: 1st Monday of September
        out.add(_nth_weekday(y, 9, 0, 1))
        # Thanksgiving: 2nd Monday of October
        out.add(_nth_weekday(y, 10, 0, 2))
        # Good Friday: two days before Easter Sunday
        out.add(easter(y) - dt.timedelta(days=2))
    # Weekend holidays move to a weekday: New Year's Day, Christmas and Boxing
    # Day to the next free weekday (as banks and governments observe them);
    # Canada Day only when it falls on a Sunday (Holidays Act, s. 2).
    observed: set[dt.date] = set()
    for y in years:
        moved = [dt.date(y, 1, 1), dt.date(y, 12, 25), dt.date(y, 12, 26)]
        if dt.date(y, 7, 1).weekday() == 6:
            moved.append(dt.date(y, 7, 1))
        for d in moved:
            if d.weekday() >= 5:
                o = d + dt.timedelta(days=1)
                while o.weekday() >= 5 or o in out or o in observed:
                    o += dt.timedelta(days=1)
                observed.add(o)
    return out | observed


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> dt.date:
    d = dt.date(year, month, 1)
    d += dt.timedelta(days=(weekday - d.weekday()) % 7)
    return d + dt.timedelta(weeks=n - 1)


def build_daily(hourly: pd.DataFrame) -> pd.DataFrame:
    """Collapse to the decision unit: one row per day.

    A curtailment is called for a whole day, so the day is the unit at which
    a policy acts and at which it is scored.
    """
    g = hourly.groupby("date", sort=True)
    peak_hour = (
        hourly.loc[g["peak_series_mw"].idxmax(), ["date", "hour_ending"]]
        .set_index("date")["hour_ending"]
        .rename("peak_hour_ending")
    )
    daily = pd.DataFrame(
        {
            "peak_mw": g["peak_series_mw"].max(),
            "mean_mw": g["peak_series_mw"].mean(),
            "peak_hour_ending": peak_hour,
            "temp_max": g["temp_c"].max(),
            "temp_mean": g["temp_c"].mean(),
            "humidex_max": g["humidex"].max(),
            "rh_mean": g["rh_pct"].mean(),
            "hoep_mean": g["hoep_cad_mwh"].mean(),
            # How many hours actually stand behind this row. A day at either
            # end of the series can be partial, and without this column a
            # partial day is indistinguishable from a complete one: its
            # "peak" is just the max of the few hours that happen to exist.
            # Nothing downstream filters on it today (both partial days fall
            # outside the scored base periods), but anyone extending the
            # series must check it before trusting peak_mw.
            "n_hours": g["peak_series_mw"].size(),
        }
    ).reset_index()

    daily["base_period"] = base_period_of(daily["date"])
    daily["dow"] = daily["date"].dt.dayofweek
    daily["month"] = daily["date"].dt.month
    daily["doy"] = daily["date"].dt.dayofyear
    hol = ontario_holidays(range(C.FIRST_YEAR - 1, C.LAST_YEAR + 2))
    daily["is_holiday"] = daily["date"].dt.date.isin(hol).astype(int)
    daily["is_weekend"] = (daily["dow"] >= 5).astype(int)
    daily["is_workday"] = (
        (1 - daily["is_weekend"]) * (1 - daily["is_holiday"])
    ).astype(int)

    # Heat accumulation: buildings soak heat over consecutive hot days, so
    # yesterday's temperature carries real information beyond today's.
    daily["cdd"] = (daily["temp_mean"] - 18.0).clip(lower=0)
    for lag in (1, 2, 3):
        daily[f"temp_max_lag{lag}"] = daily["temp_max"].shift(lag)
        daily[f"peak_mw_lag{lag}"] = daily["peak_mw"].shift(lag)
    daily["cdd_3d"] = daily["cdd"].rolling(3, min_periods=1).sum()
    daily["cdd_7d"] = daily["cdd"].rolling(7, min_periods=1).sum()
    daily["temp_max_7d"] = daily["temp_max"].rolling(7, min_periods=1).max()
    daily["peak_mw_30d"] = daily["peak_mw"].shift(1).rolling(30, min_periods=5).max()
    return daily


def main() -> None:
    hourly = build_hourly()
    daily = build_daily(hourly)
    hourly.to_parquet(C.PROCESSED / "hourly.parquet", index=False)
    daily.to_parquet(C.PROCESSED / "daily.parquet", index=False)
    print(
        f"hourly: {len(hourly):,} rows  {hourly['ts'].min():%Y-%m-%d} -> "
        f"{hourly['ts'].max():%Y-%m-%d}"
    )
    print(f"daily : {len(daily):,} rows")
    print(f"weather coverage: {hourly['temp_c'].notna().mean():.1%} of hours")
    print(f"official ICI series covers "
          f"{hourly['peak_series_is_official'].mean():.1%} of hours")


if __name__ == "__main__":
    main()
