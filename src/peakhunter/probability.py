"""The quantity a plant manager actually needs: P(today ends up in the top five).

A high forecast is not the question. The question is whether today will still
be one of the base period's five biggest hours once the rest of the season has
had its turn. Those are different things, and confusing them is what makes
peak-shaving programmes expensive.

Decomposition
-------------
The IESO takes at most one peak hour per calendar day, so the five peak hours
always fall on five different days and the day-level target is "today is one of
the top ``k`` days of the base period", with ``k = 5``. Today is in the top
``k`` exactly when at most ``k - 1`` other days beat it:

* days already past are known, so the count of those above any level is exact;
* days still to come are unknown, and each exceeds a level ``y`` with a
  probability read from that month's historical distribution. The number of
  future exceedances is a sum of independent indicators, approximated by a
  Poisson variable with rate ``lambda(y)``.

Today's own peak is itself uncertain, so the result is integrated over the
model's predictive distribution rather than evaluated at the point forecast.
That integration is what repairs the scale mismatch between shrunken
predictions and actual demand: the predictive spread puts the forecast back on
the scale of the thing being ranked.

The behaviour falls out of the arithmetic: in June ``lambda`` is large because
most of the summer is still ahead, so even a hot day scores low. By mid
September ``lambda`` has collapsed and the same forecast scores high. Once five
bigger days have already happened, the probability is zero and no forecast can
revive it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm, poisson

#: Day-level target. The IESO's one-hour-per-day rule puts the five peak hours
#: on five distinct days, by construction, in every base period.
TOP_K_DAYS = 5

#: Peak hours won per correctly called peak day. Exactly one, by the same
#: rule: a correct call can capture that day's single qualifying hour and no
#: more, however long the curtailment runs.
PEAK_HOURS_PER_PEAK_DAY = 1.0


class MonthClimatology:
    """Empirical distribution of daily peak demand, conditioned on month.

    Built only from base periods strictly before the one being scored, and
    restricted to the most recent ``lookback`` of them so that a structural
    shift in Ontario demand does not leave the climatology stale.
    """

    def __init__(self, daily: pd.DataFrame, before: str, lookback: int = 6):
        prior = sorted(b for b in daily["base_period"].unique() if b < before)
        keep = prior[-lookback:] if lookback else prior
        sub = daily[
            daily["base_period"].isin(keep) & (daily["is_workday"] == 1)
        ]
        self._by_month: dict[int, np.ndarray] = {
            int(m): np.sort(g["peak_mw"].dropna().to_numpy())
            for m, g in sub.groupby("month")
        }
        self._pooled = np.sort(sub["peak_mw"].dropna().to_numpy())

    def exceed_prob(self, month: int, y: np.ndarray) -> np.ndarray:
        """P(a workday in ``month`` has a peak above each level in ``y``)."""
        sample = self._by_month.get(int(month), self._pooled)
        if sample.size == 0:
            return np.zeros_like(y, dtype=float)
        # Fraction of the sample strictly above y, via sorted-array search.
        idx = np.searchsorted(sample, y, side="right")
        return 1.0 - idx / sample.size


def top_k_probability(
    y_pred: float,
    sigma: float,
    peaks_seen: np.ndarray,
    remaining_months: np.ndarray,
    clim: MonthClimatology,
    k: int = TOP_K_DAYS,
    n_quad: int = 41,
) -> float:
    """Probability today finishes among the base period's top ``k`` days.

    Parameters
    ----------
    y_pred, sigma
        Mean and standard deviation of today's predictive distribution.
    peaks_seen
        Realised daily peaks already observed in this base period.
    remaining_months
        Month of each at-risk day still to come, after today.
    clim
        Month-conditional climatology fitted on earlier base periods.
    """
    if sigma <= 0:
        sigma = 1.0
    # Quadrature over today's predictive distribution.
    z = np.linspace(-3.5, 3.5, n_quad)
    y = y_pred + sigma * z
    w = norm.pdf(z)
    w = w / w.sum()

    # Known competitors: days already past with a higher peak.
    seen = np.asarray(peaks_seen, dtype=float)
    n_above_seen = (
        (seen[:, None] > y[None, :]).sum(axis=0) if seen.size else np.zeros_like(y)
    )

    # Unknown competitors: Poisson rate from month climatology.
    if remaining_months.size:
        months, counts = np.unique(remaining_months, return_counts=True)
        lam = np.zeros_like(y)
        for m, c in zip(months, counts):
            lam += c * clim.exceed_prob(int(m), y)
    else:
        lam = np.zeros_like(y)

    slots = k - 1 - n_above_seen
    p = np.where(slots < 0, 0.0, poisson.cdf(np.maximum(slots, 0), lam))
    return float(np.sum(w * p))
