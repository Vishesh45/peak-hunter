"""Curtailment policies and their dollar outcomes.

A policy is a rule that looks at each day of a base period in order, using
only what is known that morning, and decides whether to call a curtailment.
Calls are limited by a budget, because every called event costs production
whether or not a peak materialises.

Six policies are compared (the ``POLICIES`` registry at the bottom):

``calendar``
    What many sites actually do: curtail on hot summer weekdays (30 C or
    more, June to September), first come, until the budget runs out.
``fixed``
    Call when the forecast daily peak clears one threshold for the season,
    calibrated on earlier years to spend roughly the budget.
``sequential``
    A threshold that relaxes as the season runs out: the ``1 - b/R`` quantile
    of the forecasts, with ``b`` calls left and ``R`` at-risk days to go.
``expected_value``
    Call when the chance the day finishes in the top five, times what a
    caught peak is worth, beats the cost of a shutdown. Greedy: it ignores
    the value of keeping a call for later, and loses to ``calendar`` at a
    seven-event budget.
``optimal_stopping``
    The same probability against the marginal value of an unspent call,
    from backward induction over the rest of the base period (:mod:`dp`).
``oracle``
    Perfect hindsight. Not achievable; it sets the ceiling against which the
    others are measured.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config as C
from .dp import ProbabilityClimatology
from .economics import class_a_ga_pool, pool_for_base_period, saving_per_captured_hour


# --------------------------------------------------------------------------
# Ground truth helpers
# --------------------------------------------------------------------------
def capturable_peaks_by_day(
    hourly: pd.DataFrame,
    base_periods: list[str],
    window: tuple[int, ...] = C.CURTAILMENT_WINDOW,
    top_n: int = 5,
) -> pd.DataFrame:
    """Peaks per day, split into those a curtailment window can reach.

    A peak hour outside the hours a site is willing to shut down cannot be
    captured even on a correctly called day, so it is counted separately.
    """
    from .truth import top_hours

    th = top_hours(hourly[hourly["base_period"].isin(base_periods)], top_n)
    th["in_window"] = th["hour_ending"].isin(window)
    return (
        th.groupby(["base_period", "date"])
        .agg(
            peaks_total=("rank", "size"),
            peaks_capturable=("in_window", "sum"),
        )
        .reset_index()
        .rename(columns={"date": "date"})
    )


def running_fifth_highest(
    hourly: pd.DataFrame, base_periods: list[str], top_n: int = 5
) -> pd.DataFrame:
    """The nth highest hour seen so far in a base period, as of each morning.

    This is the bar a new day has to clear to displace an existing peak. It is
    computed from hours strictly before the day in question, so it is known at
    decision time.
    """
    rows = []
    sub = hourly[hourly["base_period"].isin(base_periods)]
    for bp, g in sub.groupby("base_period"):
        g = g.sort_values("ts")
        heap: list[float] = []  # min-heap of the top_n largest so far
        for date, day in g.groupby(g["ts"].dt.normalize(), sort=True):
            bar = heap[0] if len(heap) >= top_n else np.nan
            rows.append(
                {
                    "base_period": bp,
                    "date": date,
                    "bar_mw": bar,
                    "n_seen": len(heap),
                }
            )
            for v in day["ontario_demand_mw"].to_numpy():
                if len(heap) < top_n:
                    heapq.heappush(heap, float(v))
                elif v > heap[0]:
                    heapq.heapreplace(heap, float(v))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Policies
# --------------------------------------------------------------------------
#: Months holding 114 of the 115 top-five hours in the record (the one
#: exception fell on 30 May 2006). Workdays in these months are the only days
#: on which the forecast-based policies consider a call; the oracle is not
#: limited to them.
RISK_MONTHS = (6, 7, 8, 9, 12, 1, 2)


@dataclass(frozen=True)
class PolicyConfig:
    budget: int = 6
    """Maximum curtailment events callable in one base period."""

    calendar_temp_c: float = 30.0

    pred_reference: np.ndarray = field(default_factory=lambda: np.array([]))
    """Out-of-sample predicted daily peaks from *earlier* base periods, used
    to set thresholds on the prediction scale. Empty for the first scored
    base period, where the policies fall back to a within-season record rule.

    Scale matters here. A regression's predictions are shrunk toward the mean,
    so a threshold read off the distribution of *actual* peaks is far out in
    the tail of the *predicted* distribution and almost never fires. Every
    threshold below is therefore quoted as a quantile of predictions.
    """

    warmup_days: int = 20
    """At-risk days that must be seen before within-season quantiles are
    trusted; until then only a season record triggers a call."""

    break_even_p: float = 0.07
    """Probability of landing in the top-k days at which calling an event
    pays for itself. Derived from the cost model, not tuned."""

    prob_climatology: object | None = None
    """Distribution of the top-k probability by month, fitted on earlier base
    periods. Supplies the option value of an unspent alarm."""


def _at_risk(days: pd.DataFrame) -> np.ndarray:
    """Days on which a call is even considered: workdays in a peak month."""
    return (
        (days["is_workday"] == 1) & days["month"].isin(RISK_MONTHS)
    ).to_numpy()


def policy_calendar(days: pd.DataFrame, cfg: PolicyConfig) -> np.ndarray:
    """Hot summer weekdays, in date order, until the budget runs out.

    This is the status quo at many sites: a rule of thumb, applied first-come.
    """
    q = (
        (days["is_workday"] == 1)
        & days["month"].isin([6, 7, 8, 9])
        & (days["temp_max"] >= cfg.calendar_temp_c)
    ).to_numpy()
    called = np.zeros(len(days), dtype=bool)
    spent = 0
    for i in range(len(days)):
        if spent >= cfg.budget:
            break
        if q[i]:
            called[i] = True
            spent += 1
    return called


def policy_fixed(days: pd.DataFrame, cfg: PolicyConfig) -> np.ndarray:
    """One threshold for the whole season, calibrated to spend the budget.

    The threshold is the quantile of prior-year predictions at which roughly
    ``budget`` at-risk days per season clear the bar. It is stationary, so it
    cannot react to a season that turns out hotter or milder than history.
    """
    risk = _at_risk(days)
    yhat = days["y_pred"].to_numpy(dtype=float)
    ref = cfg.pred_reference
    n_risk = max(int(risk.sum()), 1)
    if ref.size >= 100:
        q = 1.0 - min(1.0, cfg.budget / n_risk)
        theta = float(np.quantile(ref, q))
    else:
        theta = np.inf  # no history: behave as the record rule below
    called = np.zeros(len(days), dtype=bool)
    spent = 0
    running_max = -np.inf
    for i in range(len(days)):
        if spent >= cfg.budget:
            break
        if risk[i]:
            if yhat[i] >= theta or (np.isinf(theta) and yhat[i] > running_max):
                called[i] = True
                spent += 1
            running_max = max(running_max, yhat[i])
    return called


def policy_sequential(days: pd.DataFrame, cfg: PolicyConfig) -> np.ndarray:
    """Budgeted sequential selection with a threshold that relaxes over time.

    The structure of the problem is optimal stopping, not classification: the
    decision is irreversible, the budget is finite, and the days that remain
    are the only chance to spend it. With ``b`` alarms left and ``R`` at-risk
    days to go, a day is worth an alarm when its forecast sits in the top
    ``b / R`` of what the rest of the season is likely to offer, so the
    threshold is the ``1 - b/R`` quantile of the prediction distribution.

    Early in a base period that quantile is strict, because many chances
    remain. As September closes in, ``b / R`` rises and the rule turns
    deliberately less fussy: an unspent alarm at the end of the base period
    is worth nothing, so a late day that is merely good beats holding out for
    one that may never come.
    """
    risk = _at_risk(days)
    yhat = days["y_pred"].to_numpy(dtype=float)
    ref = cfg.pred_reference
    risk_idx = np.flatnonzero(risk)
    remaining = {idx: int((risk_idx > idx).sum()) for idx in risk_idx}

    called = np.zeros(len(days), dtype=bool)
    b = cfg.budget
    seen: list[float] = []
    running_max = -np.inf

    for i in risk_idx:
        if b <= 0:
            break
        R = remaining[i] + 1  # include today
        q = 1.0 - min(1.0, b / max(R, 1))
        pool = np.asarray(seen) if len(seen) >= cfg.warmup_days else ref
        if pool.size >= cfg.warmup_days:
            theta = float(np.quantile(pool, q))
            fire = yhat[i] >= theta
        else:
            fire = yhat[i] > running_max  # season record
        if fire:
            called[i] = True
            b -= 1
        seen.append(float(yhat[i]))
        running_max = max(running_max, yhat[i])
    return called


def policy_expected_value(days: pd.DataFrame, cfg: PolicyConfig) -> np.ndarray:
    """Call when the expected Global Adjustment saved beats the production cost.

    Requires ``p_top_k`` on the frame: the probability, computed in
    :mod:`peakhunter.probability`, that the day finishes among the base
    period's top ``k`` days. The rule is then simply economics — call when

        ``p * hours_per_peak_day * saving_per_hour > cost_per_event``

    which is a break-even probability, not a tuned hyper-parameter. The budget
    acts only as a cap on how many events operations will tolerate.
    """
    if "p_top_k" not in days:
        return np.zeros(len(days), dtype=bool)
    risk = _at_risk(days)
    p = days["p_top_k"].to_numpy(dtype=float)
    called = np.zeros(len(days), dtype=bool)
    spent = 0
    for i in range(len(days)):
        if spent >= cfg.budget:
            break
        if risk[i] and p[i] >= cfg.break_even_p:
            called[i] = True
            spent += 1
    return called


def policy_optimal_stopping(days: pd.DataFrame, cfg: PolicyConfig) -> np.ndarray:
    """Spend an alarm when today's probability beats the alarm's option value.

    The threshold comes from backward induction over the remaining at-risk
    days (see :mod:`peakhunter.dp`), so it is strict in June, when many
    chances remain and an alarm is scarce, and relaxes through September as
    the base period runs out. No tuned parameter: the threshold is the
    expected capture forgone by spending the alarm now rather than later.
    """
    from .dp import marginal_value_table, thresholds_from_table

    if "p_top_k" not in days or cfg.prob_climatology is None:
        return np.zeros(len(days), dtype=bool)
    clim = cfg.prob_climatology
    risk = _at_risk(days)
    risk_idx = np.flatnonzero(risk)
    if not clim.is_fitted or risk_idx.size == 0:
        return policy_expected_value(days, cfg)

    months = days.loc[risk, "month"].to_numpy(dtype=int)
    p = days["p_top_k"].to_numpy(dtype=float)
    V = marginal_value_table(months, clim, cfg.budget)
    theta = thresholds_from_table(V)

    called = np.zeros(len(days), dtype=bool)
    b = cfg.budget
    for j, i in enumerate(risk_idx):
        if b <= 0:
            break
        bar = max(float(theta[b, j]), cfg.break_even_p)
        if p[i] >= bar:
            called[i] = True
            b -= 1
    return called


def policy_oracle(days: pd.DataFrame, cfg: PolicyConfig) -> np.ndarray:
    """Call exactly the days that hold a capturable peak, richest first."""
    cap = days["peaks_capturable"].fillna(0).to_numpy()
    order = np.argsort(-cap, kind="stable")
    called = np.zeros(len(days), dtype=bool)
    spent = 0
    for i in order:
        if spent >= cfg.budget or cap[i] <= 0:
            break
        called[i] = True
        spent += 1
    return called


POLICIES = {
    "calendar": policy_calendar,
    "fixed": policy_fixed,
    "sequential": policy_sequential,
    "expected_value": policy_expected_value,
    "optimal_stopping": policy_optimal_stopping,
    "oracle": policy_oracle,
}


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------
def prediction_reference(
    decisions: pd.DataFrame, before_base_period: str
) -> np.ndarray:
    """At-risk-day predictions from base periods scored before this one.

    Thresholds are quoted against this, not against actual demand, so that a
    shrunken prediction distribution is compared with itself.
    """
    prior = decisions[decisions["base_period"] < before_base_period]
    if prior.empty:
        return np.array([])
    return prior.loc[_at_risk(prior), "y_pred"].to_numpy(dtype=float)


def build_decision_frame(
    predictions: pd.DataFrame, hourly: pd.DataFrame, base_periods: list[str],
    window: tuple[int, ...] = C.CURTAILMENT_WINDOW,
) -> pd.DataFrame:
    """One row per day with everything a policy may look at, plus the truth."""
    caps = capturable_peaks_by_day(hourly, base_periods, window)
    bars = running_fifth_highest(hourly, base_periods)
    df = predictions.merge(bars, on=["base_period", "date"], how="left")
    df = df.merge(caps, on=["base_period", "date"], how="left")
    df[["peaks_total", "peaks_capturable"]] = df[
        ["peaks_total", "peaks_capturable"]
    ].fillna(0)
    return df.sort_values(["base_period", "date"]).reset_index(drop=True)


def add_top_k_probability(
    decisions: pd.DataFrame,
    daily: pd.DataFrame,
    scores: pd.DataFrame,
    k: int = 5,
) -> pd.DataFrame:
    """Attach P(day finishes in the base period's top-k days) to each row.

    The predictive standard deviation for a base period is the mean
    out-of-sample RMSE of base periods scored before it, so nothing about the
    season being scored leaks into its own uncertainty estimate.
    """
    from .probability import MonthClimatology, top_k_probability

    out = []
    rmse = scores.set_index("base_period")["rmse_mw"]
    for bp in sorted(decisions["base_period"].unique()):
        days = decisions[decisions["base_period"] == bp].sort_values("date").copy()
        prior = rmse[rmse.index < bp]
        sigma = float(prior.mean()) if len(prior) else float(rmse.loc[bp])
        clim = MonthClimatology(daily, before=bp)

        risk = _at_risk(days)
        risk_months = days.loc[risk, "month"].to_numpy()
        risk_pos = np.flatnonzero(risk)
        y_true = days["y_true"].to_numpy(dtype=float)
        y_pred = days["y_pred"].to_numpy(dtype=float)

        p = np.zeros(len(days))
        for j, i in enumerate(risk_pos):
            p[i] = top_k_probability(
                y_pred=y_pred[i],
                sigma=sigma,
                peaks_seen=y_true[:i],
                remaining_months=risk_months[j + 1 :],
                clim=clim,
                k=k,
            )
        days["p_top_k"] = p
        days["sigma_mw"] = sigma
        out.append(days)
    return pd.concat(out, ignore_index=True)


def evaluate(
    decisions: pd.DataFrame,
    hourly: pd.DataFrame,
    costs: C.CostModel = C.DEFAULT_COSTS,
    budgets: tuple[int, ...] = tuple(range(1, 13)),
    margin_mw: float = 550.0,
) -> pd.DataFrame:
    """Backtest every policy at every budget, in peaks captured and dollars."""
    from .truth import margin_table

    pool = class_a_ga_pool()
    mt = margin_table(hourly).set_index("base_period")
    all_bps = sorted(decisions["base_period"].unique())
    rows = []

    for bp in all_bps:
        days = decisions[decisions["base_period"] == bp].reset_index(drop=True)
        ref = prediction_reference(decisions, bp)
        clim = ProbabilityClimatology(
            decisions, before=bp, at_risk=_at_risk(decisions)
        )
        mean_peak = float(mt.loc[bp, "mean_top5_mw"])
        pool_musd = pool_for_base_period(pool, bp)
        per_hour = saving_per_captured_hour(
            costs.curtailable_mw, mean_peak, pool_musd
        )
        total_capturable = float(days["peaks_capturable"].sum())

        from .probability import PEAK_HOURS_PER_PEAK_DAY

        break_even = costs.cost_per_event / (PEAK_HOURS_PER_PEAK_DAY * per_hour)
        for budget in budgets:
            cfg = PolicyConfig(
                budget=budget, pred_reference=ref, break_even_p=break_even,
                prob_climatology=clim,
            )
            for name, fn in POLICIES.items():
                called = fn(days, cfg)
                captured = float(days.loc[called, "peaks_capturable"].sum())
                n_calls = int(called.sum())
                ga_saved = captured * per_hour
                prod_cost = n_calls * costs.cost_per_event
                rows.append(
                    {
                        "base_period": bp,
                        "policy": name,
                        "budget": budget,
                        "calls": n_calls,
                        "peaks_captured": captured,
                        "peaks_capturable": total_capturable,
                        "capture_rate": captured / 5.0,
                        "ga_saved_cad": ga_saved,
                        "production_cost_cad": prod_cost,
                        "net_cad": ga_saved - prod_cost,
                        "saving_per_hour_cad": per_hour,
                        "class_a_pool_musd": pool_musd,
                        "mean_top5_mw": mean_peak,
                    }
                )
    return pd.DataFrame(rows)


def main() -> None:
    from .truth import complete_base_periods

    hourly = pd.read_parquet(C.PROCESSED / "hourly.parquet")
    preds = pd.read_parquet(C.PROCESSED / "predictions.parquet")
    daily = pd.read_parquet(C.PROCESSED / "daily.parquet")
    scores = pd.read_csv(C.PROCESSED / "model_scores.csv")
    bps = sorted(preds["base_period"].unique())
    dec = build_decision_frame(preds, hourly, bps)
    dec = add_top_k_probability(dec, daily, scores, k=5)
    dec.to_parquet(C.PROCESSED / "decisions.parquet", index=False)

    res = evaluate(dec, hourly[hourly["base_period"].isin(complete_base_periods(hourly))])
    res.to_parquet(C.PROCESSED / "backtest.parquet", index=False)

    piv = (
        res.groupby(["policy", "budget"])
        .agg(
            capture=("peaks_captured", "mean"),
            net=("net_cad", "mean"),
            calls=("calls", "mean"),
        )
        .reset_index()
    )
    print("mean peaks captured out of 5, by policy and alarm budget")
    print(
        piv.pivot(index="budget", columns="policy", values="capture").to_string(
            float_format=lambda v: f"{v:.2f}"
        )
    )
    print("\nmean net annual benefit, CAD (5 MW curtailable)")
    print(
        piv.pivot(index="budget", columns="policy", values="net").to_string(
            float_format=lambda v: f"{v:,.0f}"
        )
    )


if __name__ == "__main__":
    main()
