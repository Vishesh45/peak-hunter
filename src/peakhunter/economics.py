"""The money side: what a captured or missed peak hour is actually worth.

The Class A Global Adjustment pool is parsed from the IESO workbook
``Global Adjustment Components, Costs and Consumption by Class`` rather than
assumed, so the dollar figures in this project trace back to a published
source.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

_CLASS_A_COST_LABEL = "class a total (m$)"
_CLASS_A_TWH_LABEL = "class a total (twh)"


def class_a_ga_pool() -> pd.DataFrame:
    """Annual Class A Global Adjustment pool and consumption.

    Returns one row per calendar year with the pool in millions of dollars
    and Class A consumption in TWh. Monthly figures are occasionally negative
    where the IESO trues up a prior over-recovery; those months are kept so
    the annual total matches the published series.
    """
    path = C.RAW_IESO / "ga_cost_by_class.xlsx"
    xl = pd.ExcelFile(path)
    rows = []
    for sheet in xl.sheet_names:
        if not sheet.strip().isdigit():
            continue
        raw = xl.parse(sheet, header=None)
        labels = raw[0].astype(str).str.strip().str.lower()
        cost_idx = labels[labels == _CLASS_A_COST_LABEL].index
        twh_idx = labels[labels == _CLASS_A_TWH_LABEL].index
        if len(cost_idx) == 0:
            continue
        cost = pd.to_numeric(raw.loc[cost_idx[0], 1:13], errors="coerce")
        twh = (
            pd.to_numeric(raw.loc[twh_idx[0], 1:13], errors="coerce")
            if len(twh_idx)
            else pd.Series(dtype=float)
        )
        rows.append(
            {
                "year": int(sheet),
                "class_a_ga_musd": float(cost.sum(skipna=True)),
                "class_a_twh": float(twh.sum(skipna=True)) if len(twh) else np.nan,
                "months_reported": int(cost.notna().sum()),
            }
        )
    out = pd.DataFrame(rows).sort_values("year").reset_index(drop=True)
    out["ga_rate_cad_mwh"] = out["class_a_ga_musd"] * 1e6 / (
        out["class_a_twh"] * 1e6
    )
    return out


def pool_for_base_period(pool: pd.DataFrame, base_period: str) -> float:
    """Class A pool in M$ applying to a base period, e.g. ``2024-25``.

    A base period spans two calendar years (May-Dec of the first, Jan-Apr of
    the second), so the two annual pools are blended 8:4. Where a year is not
    reported, the most recent complete year is carried forward.
    """
    y0 = int(base_period.split("-")[0])
    y1 = y0 + 1
    full = pool[pool["months_reported"] == 12].set_index("year")["class_a_ga_musd"]
    if full.empty:
        return float(C.DEFAULT_COSTS.class_a_ga_pool_musd)

    def _get(y: int) -> float:
        if y in full.index:
            return float(full.loc[y])
        earlier = full[full.index <= y]
        return float(earlier.iloc[-1]) if len(earlier) else float(full.iloc[0])

    return (8.0 * _get(y0) + 4.0 * _get(y1)) / 12.0


def saving_per_captured_hour(
    curtailable_mw: float, mean_peak_mw: float, pool_musd: float
) -> float:
    """Dollars of Global Adjustment avoided per peak hour curtailed.

    A customer's Peak Demand Factor is its total demand across the five peak
    hours divided by Ontario's total demand across those same hours. Shedding
    ``curtailable_mw`` in one of the five hours removes that much from a
    numerator whose denominator is ``5 * mean_peak_mw``, and the resulting PDF
    reduction applies to the whole annual pool.
    """
    pdf_delta = curtailable_mw / (5.0 * mean_peak_mw)
    return pdf_delta * pool_musd * 1e6


def summary() -> pd.DataFrame:
    pool = class_a_ga_pool()
    return pool


if __name__ == "__main__":
    p = summary()
    print(p.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
    complete = p[p["months_reported"] == 12]
    print(
        f"\nmean annual Class A GA pool (complete years): "
        f"${complete['class_a_ga_musd'].mean():,.0f}M"
    )
    print(
        "saving per captured peak hour, 5 MW curtailable, 23,000 MW mean peak: "
        f"${saving_per_captured_hour(5.0, 23_000.0, complete['class_a_ga_musd'].mean()):,.0f}"
    )
