"""Optimal stopping: what an alarm is worth, and when to spend it.

The expected-value rule — call whenever the probability clears break-even —
is wrong here, and the corrected ground truth makes the error obvious. Under
the IESO's one-hour-per-day rule the target is the top *five* days rather than
the top two, so many ordinary June afternoons clear a break-even probability.
A greedy rule spends its budget on them and has nothing left for late July.

Calling today costs more than the production lost. It also consumes an alarm
that cannot be spent later, and that opportunity cost is the whole problem.
The correct threshold is the **marginal value of an alarm**, obtained by
backward induction over the rest of the base period.

Let ``V(b, t)`` be the expected number of peak days captured with ``b`` alarms
left and days ``t..T`` remaining. Then

    V(b, t) = E_p[ max( p + V(b-1, t+1),  V(b, t+1) ) ]

and today is worth an alarm exactly when

    p_t  >  V(b, t+1) - V(b-1, t+1)

which is the expected capture given up by spending the alarm now. In June that
difference is large, because many chances remain and an alarm is precious. By
late September it collapses toward zero: an alarm unspent at the end of the
base period is worth nothing, so the rule becomes deliberately indiscriminate.

The future probability distribution is taken from earlier base periods,
conditioned on month. That is an approximation — a day's probability depends
on how many bigger days have already occurred, which the unconditional
distribution ignores — but it needs only past data and it captures the
seasonal shape that drives the decision.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class ProbabilityClimatology:
    """Empirical distribution of the top-k probability, by month.

    Fitted on at-risk days from base periods strictly before the one being
    scored, so nothing about the season under test informs its own thresholds.
    """

    def __init__(
        self,
        decisions: pd.DataFrame,
        before: str,
        at_risk: np.ndarray | None = None,
        lookback: int = 8,
        min_samples: int = 40,
    ):
        prior = decisions[decisions["base_period"] < before]
        if at_risk is not None:
            prior = prior[at_risk[: len(decisions)][decisions["base_period"] < before]]
        keep = sorted(prior["base_period"].unique())[-lookback:]
        prior = prior[prior["base_period"].isin(keep)]
        self._by_month: dict[int, np.ndarray] = {}
        if not prior.empty:
            for m, g in prior.groupby("month"):
                v = g["p_top_k"].to_numpy(dtype=float)
                if v.size:
                    self._by_month[int(m)] = v
            self._pooled = prior["p_top_k"].to_numpy(dtype=float)
        else:
            self._pooled = np.array([])
        self._min = min_samples

    @property
    def is_fitted(self) -> bool:
        return self._pooled.size >= self._min

    def sample_for(self, month: int, n: int, rng: np.random.Generator) -> np.ndarray:
        """Draw ``n`` plausible probabilities for a day in ``month``."""
        pool = self._by_month.get(int(month))
        if pool is None or pool.size < 8:
            pool = self._pooled
        if pool.size == 0:
            return np.zeros(n)
        return rng.choice(pool, size=n, replace=True)


def marginal_value_table(
    months_remaining: np.ndarray,
    clim: ProbabilityClimatology,
    budget: int,
    n_samples: int = 400,
    seed: int = 11,
) -> np.ndarray:
    """Backward induction over the remaining at-risk days.

    Returns ``V`` with shape ``(budget + 1, T + 1)``, where ``V[b, t]`` is the
    expected capture from day ``t`` onward holding ``b`` alarms.
    """
    rng = np.random.default_rng(seed)
    T = len(months_remaining)
    V = np.zeros((budget + 1, T + 1))
    if T == 0:
        return V
    draws = [clim.sample_for(m, n_samples, rng) for m in months_remaining]
    for t in range(T - 1, -1, -1):
        p = draws[t]
        for b in range(1, budget + 1):
            take = p + V[b - 1, t + 1]
            V[b, t] = float(np.mean(np.maximum(take, V[b, t + 1])))
    return V


def thresholds_from_table(V: np.ndarray) -> np.ndarray:
    """Threshold ``theta[b, t]`` = marginal value of the b-th alarm at day t.

    Spend an alarm on day ``t`` when that day's probability exceeds it.
    """
    budget = V.shape[0] - 1
    T = V.shape[1] - 1
    theta = np.zeros((budget + 1, T))
    for b in range(1, budget + 1):
        theta[b, :] = V[b, 1 : T + 1] - V[b - 1, 1 : T + 1]
    return theta
