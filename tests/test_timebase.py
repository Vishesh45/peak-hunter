"""Tests that assert the claims the analysis rests on."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from peakhunter import config as C  # noqa: E402
from peakhunter.build import base_period_of, humidex  # noqa: E402
from peakhunter.probability import (  # noqa: E402
    MonthClimatology,
    top_k_probability,
)

HOURLY = C.PROCESSED / "hourly.parquet"
pytestmark = pytest.mark.skipif(
    not HOURLY.exists(), reason="run `make build` first"
)


@pytest.fixture(scope="module")
def hourly() -> pd.DataFrame:
    return pd.read_parquet(HOURLY)


# --------------------------------------------------------------------------
# Timebase: the join between IESO and ECCC assumes both are EST year-round.
# --------------------------------------------------------------------------
def test_every_day_has_24_hours(hourly):
    counts = hourly.groupby(hourly["ts"].dt.normalize()).size()
    full_days = counts.iloc[1:-1]
    assert (full_days == 24).mean() > 0.999


def test_leap_year_has_8784_hours(hourly):
    for year in (2004, 2012, 2016, 2020, 2024):
        n = (hourly["ts"].dt.year == year).sum()
        assert n == 8784, f"{year} had {n} hours, expected 8784 under EST"


def test_no_dst_duplicate_or_gap(hourly):
    """A series shifted by DST would show a duplicated or missing 02:00."""
    assert hourly["ts"].is_unique
    march = hourly[(hourly["ts"].dt.month == 3) & (hourly["ts"].dt.year == 2024)]
    assert len(march) == 31 * 24


def test_weather_coverage_is_complete(hourly):
    assert hourly["temp_c"].notna().mean() > 0.99


# --------------------------------------------------------------------------
# Base period labelling
# --------------------------------------------------------------------------
def test_base_period_boundaries():
    ts = pd.Series(pd.to_datetime([
        "2024-04-30 23:00", "2024-05-01 00:00", "2025-04-30 23:00",
        "2025-05-01 00:00",
    ]))
    assert base_period_of(ts).tolist() == [
        "2023-24", "2024-25", "2024-25", "2025-26"
    ]


def test_holiday_calendar():
    """Ontario's public holidays, with the days that are easy to miss.

    Good Friday moves with Easter; Family Day began in 2008; Canada Day on a
    Sunday is observed on the Monday (Holidays Act); Christmas and Boxing Day
    on a weekend move to the next free weekdays. An earlier calendar missed all
    of these, and a hot 2 July 2018 was treated as a working day.
    """
    import datetime as dt

    from peakhunter.build import ontario_holidays

    h = ontario_holidays(range(2003, 2027))
    assert dt.date(2024, 3, 29) in h          # Good Friday
    assert dt.date(2007, 2, 19) not in h      # no Family Day before 2008
    assert dt.date(2008, 2, 18) in h          # first Family Day
    assert dt.date(2018, 7, 2) in h           # Canada Day observed
    assert dt.date(2023, 7, 3) not in h       # Saturday Canada Day: no Monday
    assert {dt.date(2021, 12, 27), dt.date(2021, 12, 28)} <= h


def test_humidex_exceeds_temperature_when_humid():
    t = pd.Series([30.0, 30.0])
    rh = pd.Series([20.0, 90.0])
    h = humidex(t, rh)
    assert h.iloc[1] > h.iloc[0] > 25


# --------------------------------------------------------------------------
# The headline difficulty claims
# --------------------------------------------------------------------------
def test_margin_between_fifth_and_sixth_is_tiny(hourly):
    from peakhunter.truth import margin_table

    mt = margin_table(hourly)
    assert mt["margin_5_6_pct"].median() < 2.0
    assert mt["margin_5_6_mw"].median() < 400


def test_reproduces_iesos_published_peaks(hourly):
    """The headline validation: match the IESO's own settlement results.

    This is the test that caught the original error. Ranking raw hours put
    most of a base period's "top five" on one afternoon; the IESO takes one
    hour per calendar day.
    """
    from peakhunter.truth import validate_against_official

    val = validate_against_official(hourly)
    assert not val.empty, "official fixture missing"
    total = int(val["n_official"].sum())
    assert int(val["date_match"].sum()) == total
    assert int(val["order_match"].sum()) == total


def test_five_peaks_always_fall_on_five_distinct_days(hourly):
    from peakhunter.truth import top_hours

    per_bp = top_hours(hourly).groupby("base_period")["date"].nunique()
    assert (per_bp == 5).all()


def test_one_peak_hour_per_day(hourly):
    from peakhunter.truth import top_hours

    th = top_hours(hourly)
    counts = th.groupby(["base_period", "date"]).size()
    assert counts.max() == 1


def test_ici_guard_rejects_halved_values():
    from peakhunter.build import _guard_ici_series

    ref = pd.Series([20_000.0, 20_000.0, 20_000.0])
    ici = pd.Series([20_000.0, 10_000.0, 19_950.0])
    out = _guard_ici_series(ici, ref)
    assert out.iloc[0] == 20_000.0
    assert pd.isna(out.iloc[1])
    assert out.iloc[2] == 19_950.0


def test_peaks_concentrate_in_the_curtailment_window(hourly):
    from peakhunter.truth import characterise

    assert characterise(hourly)["share_in_curtailment_window"] > 0.8


# --------------------------------------------------------------------------
# Probability model behaviour
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def clim() -> MonthClimatology:
    daily = pd.read_parquet(C.PROCESSED / "daily.parquet")
    return MonthClimatology(daily, before="2024-25")


def test_weather_content_validation_rejects_empty_rows(tmp_path):
    """A retired ECCC station returns full-size CSVs with no readings."""
    from peakhunter.download import _has_temperatures

    header = '"Date/Time (LST)","Temp (\u00b0C)","Rel Hum (%)"\n'
    empty = tmp_path / "empty.csv"
    empty.write_text(header + '"2005-07-01 00:00","",""\n' * 100)
    full = tmp_path / "full.csv"
    full.write_text(header + '"2005-07-01 00:00","21.4","62"\n' * 100)
    assert not _has_temperatures(empty)
    assert _has_temperatures(full)


def test_every_station_reports_in_every_year():
    """All seven stations, every year.

    A wrong or missing station ID raises no error: the population weights
    renormalise over whichever stations are left, and the 'seven-station'
    temperature quietly becomes a four-station one. Earlier versions of the
    station table did exactly that for 2003-2013. This pins the coverage.
    """
    h = pd.read_parquet(C.PROCESSED / "hourly.parquet", columns=["ts", "n_stations"])
    by_year = h.groupby(h["ts"].dt.year)["n_stations"].mean()
    assert by_year.min() >= 6.5, by_year[by_year < 6.5].round(2).to_dict()


def test_weather_month_in_progress_is_kept(tmp_path):
    """The current month's file has blank rows for hours still to come.

    Judged against all 744 rows, ten days of readings look 'mostly empty' and
    a fresh download used to delete the newest weather. Only hours that have
    already happened count.
    """
    from datetime import datetime, timedelta

    from peakhunter.download import _has_temperatures, _temperature_readings

    header = '"Date/Time (LST)","Temp (°C)"\n'
    start = datetime(2026, 12, 1)
    rows = []
    for h in range(31 * 24):
        stamp = (start + timedelta(hours=h)).strftime("%Y-%m-%d %H:%M")
        rows.append(f'"{stamp}","{"-3.5" if h < 10 * 24 else ""}"\n')
    month = tmp_path / "month.csv"
    month.write_text(header + "".join(rows))
    ten_days_in = datetime(2026, 12, 10, 23, 0)
    assert _temperature_readings(month, now=ten_days_in) == (240, 240)
    assert _has_temperatures(month, now=ten_days_in)
    # The same file judged once the month is over is mostly blank again.
    assert not _has_temperatures(month, now=datetime(2027, 1, 15))


def test_probability_is_bounded(clim):
    p = top_k_probability(
        23_000, 500, np.array([]), np.array([7] * 40), clim, k=5
    )
    assert 0.0 <= p <= 1.0


def test_probability_rises_as_the_season_runs_out(clim):
    """Identical forecast, fewer remaining chances, higher probability."""
    early = top_k_probability(
        23_000, 500, np.array([]), np.array([7] * 60), clim, k=5
    )
    late = top_k_probability(
        23_000, 500, np.array([]), np.array([9] * 3), clim, k=5
    )
    assert late > early


def test_probability_collapses_once_k_bigger_days_have_happened(clim):
    seen = np.array([26_000.0, 25_500.0, 25_200.0, 25_100.0, 25_000.0])
    p = top_k_probability(23_000, 500, seen, np.array([9] * 5), clim, k=5)
    assert p < 0.02


def test_alarm_option_value_falls_as_the_season_runs_out():
    """The threshold must relax: an unspent alarm expires worthless."""
    from peakhunter.dp import marginal_value_table, thresholds_from_table

    class _Flat:
        is_fitted = True

        def sample_for(self, month, n, rng):
            return rng.uniform(0.0, 0.4, size=n)

    months = np.array([7] * 60)
    V = marginal_value_table(months, _Flat(), budget=3, n_samples=300)
    theta = thresholds_from_table(V)[3]
    assert theta[0] > theta[-1]
    assert theta[-1] >= 0.0


def test_paired_bootstrap_detects_a_real_difference():
    from peakhunter.inference import paired_bootstrap

    rng = np.random.default_rng(0)
    n = 40
    base = rng.normal(0, 1_000, n)
    df = pd.DataFrame(
        {
            "base_period": list(range(n)) * 2,
            "policy": ["a"] * n + ["b"] * n,
            "budget": 3,
            "net_cad": np.concatenate([base + 5_000, base]),
            "peaks_captured": 0.0,
            "calls": 0.0,
        }
    )
    r = paired_bootstrap(df, "a", "b", budget=3, n_boot=4_000)
    assert r["p_value"] < 0.01
    assert r["ci_lo"] > 0


def test_higher_forecast_scores_higher(clim):
    lo = top_k_probability(21_000, 500, np.array([]), np.array([7] * 20), clim)
    hi = top_k_probability(24_500, 500, np.array([]), np.array([7] * 20), clim)
    assert hi > lo


# --------------------------------------------------------------------------
# Economics
# --------------------------------------------------------------------------
def test_saving_scales_linearly_with_curtailable_load():
    from peakhunter.economics import saving_per_captured_hour

    a = saving_per_captured_hour(5.0, 23_000.0, 1_574.0)
    b = saving_per_captured_hour(10.0, 23_000.0, 1_574.0)
    assert b == pytest.approx(2 * a)


def test_saving_per_hour_is_in_a_sane_range():
    from peakhunter.economics import saving_per_captured_hour

    v = saving_per_captured_hour(5.0, 23_000.0, 1_574.0)
    assert 20_000 < v < 200_000


# --------------------------------------------------------------------------
# No leakage: a model may only see base periods that already ended.
# --------------------------------------------------------------------------
def test_walk_forward_training_window_precedes_test(hourly):
    from peakhunter.model import walk_forward
    from peakhunter.truth import complete_base_periods

    daily = pd.read_parquet(C.PROCESSED / "daily.parquet")
    bps = complete_base_periods(hourly)[:4]
    res = walk_forward(daily, bps)
    for _, row in res.scores.iterrows():
        start = pd.Timestamp(year=int(row["base_period"][:4]), month=5, day=1)
        n_before = (daily["date"] < start).sum()
        assert row["n_train_days"] <= n_before
