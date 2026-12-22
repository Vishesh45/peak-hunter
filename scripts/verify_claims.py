"""Check every headline claim in the README and career copy against the data.

Run before publishing anything. This exists because the first version of this
project shipped a figure that had gone stale after a pipeline change, and the
only reason it was caught was a check like this one.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from peakhunter import config as C  # noqa: E402

P = C.PROCESSED
FAILURES: list[str] = []
PERFORMED: list[str] = []

#: The number of checks the write-ups say this script performs. Quoted in
#: README.md, in "Peak Hunter - Explained for Everyone" and in the Standard
#: Operating Procedure. Asserted at the end of main(), so adding a check
#: without updating the prose fails the run.
#:
#: This exists because the count went stale within an hour of being written:
#: twelve checks were added to catch a class of stale figure, and the sentence
#: describing the script was itself left stale. A number in prose that nothing
#: verifies will rot, including a number about verification.
DOCUMENTED_CLAIM_COUNT = 98


def check(name: str, got: float, claimed: float, tol: float = 0.02,
          floor: float = 0.011) -> None:
    """Compare a computed value with the figure published in the write-up.

    ``floor`` is the smallest absolute gap ever tolerated. It suits counts and
    shares; a p-value needs a far smaller one, or 0.009 'matches' 0.017.
    """
    ok = abs(got - claimed) <= max(abs(claimed) * tol, floor)
    PERFORMED.append(name)
    print(f"  {'PASS' if ok else 'FAIL'}  {name}: got {got:,.4g} / claimed {claimed:,.4g}")
    if not ok:
        FAILURES.append(name)


def main() -> int:
    h = pd.read_parquet(P / "hourly.parquet")
    bt = pd.read_parquet(P / "backtest.parquet")
    mt = pd.read_csv(P / "margins.csv")
    t5 = pd.read_csv(P / "top5_hours.csv", parse_dates=["ts"])
    val = pd.read_csv(P / "official_validation.csv")
    sc = pd.read_csv(P / "model_scores.csv")
    cmp_ = pd.read_csv(P / "policy_comparison.csv")
    bake = pd.read_csv(P / "model_bakeoff.csv").set_index("model")
    s3 = pd.read_csv(P / "sensitivity_budget3.csv")
    em = pd.read_csv(P / "marginal_emissions.csv").iloc[0]
    fm = pd.read_csv(P / "peak_fuel_mix.csv").set_index("fuel")

    print("DATA")
    check("hours of demand data", len(h), 209_880)
    check("base periods", mt["base_period"].nunique(), 23)
    check("base periods scored", bt["base_period"].nunique(), 21)
    check("weather station-months",
          len(list(C.RAW_WEATHER.glob("*.csv"))), 2_016, tol=0)
    check("raw files in the archive",
          sum(1 for f in C.RAW.rglob("*") if f.is_file()), 2_082, tol=0)
    # A wrong station ID raises no error: the population weights renormalise
    # over whichever stations are left. That is how three stations went
    # missing for 2003-2013 in an earlier version, so coverage is a claim.
    by_year = h.groupby(h["ts"].dt.year)["n_stations"].mean()
    check("stations reporting, lowest yearly average", by_year.min(), 7)

    print("CLEANING")
    # The facts behind README "Cleaning decisions" and the Step 3 write-ups.
    from peakhunter.build import load_ici_demand, ontario_holidays
    ici = load_ici_demand().dropna(subset=["ici_demand_mw"])
    check("ICI hours published", len(ici), 40_424, tol=0)
    both = ici.merge(h[["ts", "ontario_demand_mw"]], on="ts")
    ratio = both["ici_demand_mw"] / both["ontario_demand_mw"]
    check("ICI hours shared with the main report", len(both), 40_403, tol=0)
    check("ICI hours within 2% of the main report", (abs(ratio - 1) <= 0.02).sum(), 40_396, tol=0)
    check("ICI hours set aside", (abs(ratio - 1) > 0.02).sum(), 7, tol=0)
    check("ICI hours near half", ratio.between(0.48, 0.52).sum(), 4, tol=0)
    low = h.loc[h["ontario_demand_mw"].idxmin()]
    check("lowest hour, MW (14 Aug 2003 blackout)", low["ontario_demand_mw"], 2_270, tol=0)
    check("lowest hour is hour ending 17", low["hour_ending"], 17, tol=0)
    check("hours with no weather station reporting", h["n_stations"].isna().sum(), 13, tol=0)
    d25 = pd.read_parquet(P / "daily.parquet")
    d25 = d25[d25["base_period"] == "2025-26"].copy()
    d25["rank"] = d25["peak_mw"].rank(ascending=False)
    check("1 May 2025 rank in its base period",
          d25.loc[d25["date"] == "2025-05-01", "rank"].iloc[0], 329, tol=0)
    q1, q3 = h["ontario_demand_mw"].quantile([0.25, 0.75])
    fence = q3 + 1.5 * (q3 - q1)
    pk = t5[["ts"]].merge(h[["ts", "ontario_demand_mw"]], on="ts")
    check("peak hours a 1.5 IQR outlier rule would delete", (pk["ontario_demand_mw"] > fence).sum(), 59, tol=0)
    check("peak hours in the risk months", t5["ts"].dt.month.isin([6, 7, 8, 9, 12, 1, 2]).sum(), 114, tol=0)
    import datetime as _dt
    hol = ontario_holidays(range(2003, 2027))
    PERFORMED.append("holiday calendar: Good Friday, Family Day from 2008, 2 July 2018")
    ok = (_dt.date(2024, 3, 29) in hol and _dt.date(2007, 2, 19) not in hol
          and _dt.date(2018, 7, 2) in hol)
    print(f"  {'PASS' if ok else 'FAIL'}  holiday calendar: Good Friday, Family Day from 2008, 2 July 2018")
    if not ok:
        FAILURES.append("holiday calendar")

    print("VALIDATION AGAINST IESO")
    check("exact matches", val["order_match"].sum(), 20)
    check("date matches", val["date_match"].sum(), 20)
    check("official peaks checked", val["n_official"].sum(), 20)

    print("DIFFICULTY")
    check("median 5-6 day margin, MW", mt["margin_5_6_mw"].median(), 133)
    check("median margin, %", mt["margin_5_6_pct"].median(), 0.57)
    check("median days within 500 MW", mt["days_within_500mw"].median(), 3)
    check("share in 15-20 window",
          t5["hour_ending"].isin(range(15, 21)).mean(), 0.896)
    check("share on a workday", (t5["ts"].dt.dayofweek < 5).mean(), 0.974)
    check("share Jun-Sep", t5["ts"].dt.month.isin([6, 7, 8, 9]).mean(), 0.878)
    check("non-summer peak hours",
          (~t5["ts"].dt.month.isin([6, 7, 8, 9])).sum(), 14)
    check("model MAE, MW",
          (sc["mae_mw"] * sc["n_test_days"]).sum() / sc["n_test_days"].sum(), 431)

    print("WINTER RISK CLAIMS")
    t5["summer"] = t5["ts"].dt.month.isin([6, 7, 8, 9])
    by_bp = t5.groupby("base_period")["summer"].sum()
    check("2004-05 summer peaks (claim: none)", by_bp.loc["2004-05"], 0)
    check("2014-15 summer peaks (claim: two)", by_bp.loc["2014-15"], 2)
    check("base periods with all 5 in summer", (by_bp == 5).sum(), 18)
    check("base periods with a winter peak", (by_bp < 5).sum(), 5)
    w0405 = t5[t5["base_period"] == "2004-05"]
    check("2004-05 peaks in Dec/Jan",
          w0405["ts"].dt.month.isin([12, 1]).sum(), 5)
    check("2004-05 coldest peak, C", w0405["temp_c"].min(), -19.3, tol=0.05)
    check("2004-05 mildest peak, C", w0405["temp_c"].max(), -13.1, tol=0.05)
    w1415 = t5[(t5["base_period"] == "2014-15") & ~t5["summer"]]
    check("2014-15 winter peaks (claim: three)", len(w1415), 3)

    print("CURTAILMENT WINDOW")
    # Hour-ending 15 covers 14:00-15:00, so the window is 14:00-20:00, not
    # 15:00-20:00. The documents state it in clock time, so assert the mapping.
    sample = h[h["hour_ending"] == 15].iloc[0]
    check("hour ending 15 starts at 14:00", sample["ts"].hour, 14)
    check("window first clock hour", min(C.CURTAILMENT_WINDOW) - 1, 14)
    check("window last clock hour", max(C.CURTAILMENT_WINDOW), 20)

    print("PEAK STRUCTURE")
    per_bp = t5.groupby("base_period")["date"].nunique()
    check("distinct peak days per base period", per_bp.mean(), 5.0)
    check("max peaks on any one day",
          t5.groupby(["base_period", "date"]).size().max(), 1)

    print("ECONOMICS")
    check("saving per captured hour, CAD",
          bt["saving_per_hour_cad"].mean(), 57_967)
    summer = t5[t5["ts"].dt.month.isin([6, 7, 8, 9])]
    check("average temperature at summer peak hours, C",
          summer["temp_c"].mean(), 31.3, tol=0.01)

    print("RESULTS AT BUDGET 3")
    g3 = bt[bt["budget"] == 3].groupby("policy").agg(
        p=("peaks_captured", "mean"), n=("net_cad", "mean"),
        c=("calls", "mean"))
    for pol, pk, net in [("optimal_stopping", 1.62, 61_201),
                         ("calendar", 1.29, 35_984),
                         ("sequential", 1.48, 49_021),
                         ("expected_value", 1.33, 41_972),
                         ("oracle", 2.95, 136_311)]:
        check(f"{pol} peaks", g3.loc[pol, "p"], pk)
        check(f"{pol} net", g3.loc[pol, "n"], net)

    # Net is computed year by year, then averaged. The documents show the
    # split, and warn that multiplying averages does not tie, so both are
    # claims.
    b3 = bt[bt["budget"] == 3]
    for pol, saved, cost in [("optimal_stopping", 93_201, 32_000),
                             ("calendar", 70_270, 34_286)]:
        one = b3[b3["policy"] == pol]
        check(f"{pol} GA saved", one["ga_saved_cad"].mean(), saved)
        check(f"{pol} shutdown cost", one["production_cost_cad"].mean(), cost)
    naive = (g3.loc["optimal_stopping", "p"] * bt["saving_per_hour_cad"].mean()
             - g3.loc["optimal_stopping", "c"] * C.CostModel().cost_per_event)
    check("product of averages (the figure that does not tie)", naive, 61_851)

    # What-ifs quoted in the question banks: every year at the 2025 pool,
    # and a site that can shed more or less than 5 MW (calls held as made).
    pool25 = 863.8
    s25 = b3.assign(n=b3["ga_saved_cad"] * pool25 / b3["class_a_pool_musd"]
                    - b3["production_cost_cad"]).groupby("policy")["n"].mean()
    check("value per peak hour at the 2025 pool",
          (bt["saving_per_hour_cad"] * pool25 / bt["class_a_pool_musd"]).mean(), 36_987)
    check("optimal_stopping net at the 2025 pool", s25.loc["optimal_stopping"], 28_092)
    check("calendar net at the 2025 pool", s25.loc["calendar"], 13_011)
    for mw, os_net, cal_net in [(2.5, 14_601, 849), (10, 154_403, 106_253)]:
        smw = b3.assign(n=b3["ga_saved_cad"] * mw / 5
                        - b3["production_cost_cad"]).groupby("policy")["n"].mean()
        check(f"optimal_stopping net at {mw} MW", smw.loc["optimal_stopping"], os_net)
        check(f"calendar net at {mw} MW", smw.loc["calendar"], cal_net, tol=0.05, floor=50)

    # The README tells the story of a first attempt that lost to a rule of
    # thumb. Those two figures carry the argument, so they are checked like
    # any headline number rather than left to memory.
    print("THE FAILED FIRST ATTEMPT, AT BUDGET 7")
    g7 = bt[bt["budget"] == 7].groupby("policy")["net_cad"].mean()
    check("greedy expected-value net at budget 7", g7.loc["expected_value"], 39_979)
    check("calendar net at budget 7", g7.loc["calendar"], 73_824)

    print("INFERENCE")
    os_ = cmp_[cmp_["policy_a"] == "optimal_stopping"].set_index("budget")
    for b, diff, p in [(1, 13_275, 0.046), (2, 28_714, 0.0073), (3, 25_218, 0.110)]:
        check(f"budget {b} advantage", os_.loc[b, "mean_diff"], diff)
        check(f"budget {b} p-value", os_.loc[b, "p_value"], p, tol=0.05, floor=0.001)
    # Budgets 1 and 2 clear the 5% line (budget 1 only just, and it moved
    # with the holiday-calendar fix). The write-ups say so; hold them to it.
    for b in (1, 2):
        pv = os_.loc[b, "p_value"]
        PERFORMED.append(f"budget {b} significant")
        print(f"  {'PASS' if pv < 0.05 else 'FAIL'}  budget {b} significant: p={pv:.3f}")
        if pv >= 0.05:
            FAILURES.append(f"budget {b} significance")
    b3row = os_.loc[3]
    for what, got, claimed in [("wins", b3row["n_wins"], 9), ("losses", b3row["n_losses"], 6),
                               ("ties", b3row["n_base_periods"] - b3row["n_wins"] - b3row["n_losses"], 6)]:
        check(f"budget 3 {what} of 21", got, claimed, tol=0)
    for b in (3, 5, 7, 10):
        pv = os_.loc[b, "p_value"]
        ok = pv > 0.05
        PERFORMED.append(f"budget {b} not significant")
        print(f"  {'PASS' if ok else 'FAIL'}  budget {b} not significant: p={pv:.3f}")
        if not ok:
            FAILURES.append(f"budget {b} significance")

    print("SENSITIVITY AT BUDGET 3")
    for noise, exp in [(0.0, 1.70), (1.0, 1.82), (1.5, 1.84), (2.5, 1.47)]:
        o = s3[(s3["policy"] == "optimal_stopping")
               & (s3["forecast_noise_c"] == noise)]["net_cad"].iloc[0]
        c = s3[(s3["policy"] == "calendar")
               & (s3["forecast_noise_c"] == noise)]["net_cad"].iloc[0]
        check(f"{noise} C advantage multiple", o / c, exp, tol=0.03)

    print("MODEL BAKE-OFF")
    check("gradient boosting MAE", bake.loc["gradient boosting", "mae_mw"], 431)
    check("random forest MAE", bake.loc["random forest", "mae_mw"], 504)
    check("ridge MAE", bake.loc["ridge", "mae_mw"], 538)
    check("baseline MAE", bake.loc["mean baseline", "mae_mw"], 1_807)

    print("EMISSIONS")
    check("gas MW per demand MW", em["gas_mw_per_demand_mw"], 0.515)
    check("t CO2e per MWh curtailed", em["t_co2_per_mwh_curtailed"], 0.232)
    check("gas share at peak", fm.loc["gas", "peak_share"], 0.24, tol=0.05)
    check("gas share summer avg", fm.loc["gas", "summer_share"], 0.14, tol=0.05)

    # A day at the edge of the series, or one the source published with a gap,
    # can stand on fewer than 24 hours. Its "peak" is then only the max of the
    # hours that exist, which is a silent understatement. Both partial days are
    # kept deliberately, so the guard is not that they are absent but that
    # neither can ever be ranked as a peak day.
    print("PARTIAL DAYS")
    dly = pd.read_parquet(P / "daily.parquet")
    part = dly[dly["n_hours"] < 24]
    check("partial days in the series", len(part), 2, tol=0)
    peak_dates = set(pd.to_datetime(t5["date"]).dt.date)
    overlap = peak_dates & set(pd.to_datetime(part["date"]).dt.date)
    PERFORMED.append("no partial day is a peak day")
    print(f"  {'PASS' if not overlap else 'FAIL'}  no partial day is a peak day: "
          f"{sorted(overlap) if overlap else 'none overlap'}")
    if overlap:
        FAILURES.append("no partial day is a peak day")
    worst = (part["peak_mw"].max() if len(part) else 0.0)
    fifth = dly.groupby("base_period")["peak_mw"].nlargest(5).groupby(level=0).min().min()
    PERFORMED.append("partial days sit far below any 5th-place day")
    print(f"  {'PASS' if worst < fifth else 'FAIL'}  partial days sit far below any "
          f"5th-place day: {worst:,.0f} MW vs {fifth:,.0f} MW")
    if worst >= fifth:
        FAILURES.append("partial days sit far below any 5th-place day")

    print("\nSELF-CHECK")
    n = len(PERFORMED)
    if n == DOCUMENTED_CLAIM_COUNT:
        print(f"  PASS  checks performed matches the documented count: {n}")
    else:
        print(f"  FAIL  this script performs {n} checks, but the write-ups say "
              f"{DOCUMENTED_CLAIM_COUNT}. Update both, then DOCUMENTED_CLAIM_COUNT.")
        FAILURES.append("documented claim count")

    print()
    if FAILURES:
        print(f"{len(FAILURES)} CLAIM(S) FAILED: {', '.join(FAILURES)}")
        return 1
    print("all claims verified against the data")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
