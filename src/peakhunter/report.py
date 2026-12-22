"""Figures for the README and a JSON export for the dashboard."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C

INK = "#15202b"
MUTED = "#6b7785"
GRID = "#e3e8ee"
ACCENT = "#b4462a"
BLUE = "#2f6f9f"
GREEN = "#3f7a52"
SAND = "#c9a227"

plt.rcParams.update(
    {
        "figure.dpi": 130,
        "savefig.dpi": 130,
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.bbox": "tight",
        "figure.facecolor": "white",
    }
)

POLICY_LABEL = {
    "calendar": "Calendar rule of thumb",
    "fixed": "Fixed forecast threshold",
    "sequential": "Budgeted sequential",
    "expected_value": "Expected value (greedy)",
    "optimal_stopping": "Optimal stopping (this work)",
    "oracle": "Perfect hindsight",
}
POLICY_COLOR = {
    "calendar": MUTED,
    "fixed": SAND,
    "sequential": "#7c8aa0",
    "expected_value": "#c98f7a",
    "optimal_stopping": ACCENT,
    "oracle": GREEN,
}
POLICY_ORDER = ["oracle", "optimal_stopping", "expected_value", "sequential",
                "calendar", "fixed"]


def fig_margin(hourly: pd.DataFrame, path) -> None:
    """Why the problem is hard: fifth place is decided by almost nothing."""
    from .truth import margin_table

    mt = margin_table(hourly)
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    ax.bar(mt["base_period"], mt["margin_5_6_mw"], color=ACCENT, width=0.62)
    ax.axhline(
        mt["margin_5_6_mw"].median(),
        color=INK,
        ls="--",
        lw=1,
        label=f"median {mt['margin_5_6_mw'].median():,.0f} MW",
    )
    ax.set_ylabel("MW between 5th and 6th\nhighest hour")
    ax.set_title("Fifth place among days is decided by a rounding error")
    ax.tick_params(axis="x", rotation=60)
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right")
    fig.text(
        0.0, -0.17,
        "The IESO takes one peak hour per day, so the contest is between days. "
        "Ontario peak demand is around\n23,000 MW, making the median margin a "
        "fraction of a percent of system load.",
        fontsize=8, color=MUTED,
    )
    fig.savefig(path)
    plt.close(fig)


def fig_validation(path) -> None:
    """Agreement with the IESO's own published peaks."""
    val = pd.read_csv(C.PROCESSED / "official_validation.csv")
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    x = np.arange(len(val))
    ax.bar(x - 0.2, val["n_official"], 0.4, color=GRID, label="IESO published")
    ax.bar(x + 0.2, val["order_match"], 0.4, color=GREEN,
           label="reproduced exactly")
    for i, r in enumerate(val.itertuples()):
        ax.text(i + 0.2, r.order_match + 0.15, f"{r.order_match}/{r.n_official}",
                ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(val["base_period"])
    ax.set_ylabel("peak hours")
    ax.set_title("Reproducing the IESO's published peaks")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.set_ylim(0, val["n_official"].max() + 1.6)
    fig.savefig(path)
    plt.close(fig)


def fig_when(hourly: pd.DataFrame, path) -> None:
    """When the peaks land, by month and hour."""
    from .truth import top_hours

    th = top_hours(hourly)
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.0))
    m = th["ts"].dt.month.value_counts().reindex(range(1, 13), fill_value=0)
    names = ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"]
    axes[0].bar(names, m.values, color=[ACCENT if v else GRID for v in m.values],
                width=0.65)
    axes[0].set_title("Month of the top-5 hours")
    h = th["hour_ending"].value_counts().reindex(range(1, 25), fill_value=0)
    cols = [ACCENT if x in C.CURTAILMENT_WINDOW else GRID for x in h.index]
    axes[1].bar(h.index, h.values, color=cols, width=0.7)
    axes[1].set_title("Hour ending (EST) of the top-5 hours")
    axes[1].set_xticks([1, 6, 12, 15, 18, 20, 24])
    for a in axes:
        a.grid(axis="y", color=GRID, lw=0.7)
        a.set_axisbelow(True)
        a.set_ylabel("count")
    fig.text(0.0, -0.08,
             "Highlighted bars: the 15:00-20:00 curtailment window, which covers "
             "90% of peak hours. Note 2004-05,\nwhose five peak hours ALL fell in "
             "December and January: a summer-only rule fails entirely that year.",
             fontsize=8, color=MUTED)
    fig.savefig(path)
    plt.close(fig)


def fig_frontier(bt: pd.DataFrame, path) -> None:
    """The decision curve: peaks captured against events called."""
    g = (
        bt.groupby(["policy", "budget"])
        .agg(calls=("calls", "mean"), peaks=("peaks_captured", "mean"),
             net=("net_cad", "mean"))
        .reset_index()
    )
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4))
    for pol in POLICY_ORDER:
        s = g[g["policy"] == pol].sort_values("calls")
        axes[0].plot(s["calls"], s["peaks"], "o-", ms=3.2, lw=1.6,
                     color=POLICY_COLOR[pol], label=POLICY_LABEL[pol])
        s2 = g[g["policy"] == pol].sort_values("budget")
        axes[1].plot(s2["budget"], s2["net"] / 1000, "o-", ms=3.2, lw=1.6,
                     color=POLICY_COLOR[pol])
    axes[0].set_xlabel("curtailment events called per year")
    axes[0].set_ylabel("peak hours captured (of 5)")
    axes[0].set_title("Capture against operational disruption")
    axes[0].set_ylim(0, 5)
    axes[1].set_xlabel("event budget")
    axes[1].set_ylabel("net benefit, $000s / year")
    axes[1].set_title("Net benefit, 5 MW curtailable")
    for a in axes:
        a.grid(color=GRID, lw=0.7)
        a.set_axisbelow(True)
    axes[0].legend(frameon=False, fontsize=7.6, loc="lower right")
    fig.savefig(path)
    plt.close(fig)


def fig_sensitivity(sens: pd.DataFrame, path) -> None:
    """The binding constraint is the weather forecast, not the model."""
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    for pol in [p for p in POLICY_ORDER if p != "oracle"]:
        s = sens[sens["policy"] == pol].sort_values("forecast_noise_c")
        ax.plot(s["forecast_noise_c"], s["net_cad"] / 1000, "o-", ms=4, lw=1.8,
                color=POLICY_COLOR[pol], label=POLICY_LABEL[pol])
    ax.axvline(1.5, color=INK, ls=":", lw=1)
    ax.text(1.55, ax.get_ylim()[1] * 0.96, "realistic day-ahead\nforecast error",
            fontsize=7.6, color=INK, va="top")
    ax.set_xlabel("temperature forecast error injected, °C (MAE)")
    ax.set_ylabel("net benefit, $000s / year")
    ax.set_title("The model's edge is a forecast-quality story")
    ax.grid(color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7.6)
    fig.savefig(path)
    plt.close(fig)


def export_dashboard_data(out: dict, sens: pd.DataFrame) -> dict:
    """Compact JSON for the interactive dashboard."""
    from .economics import class_a_ga_pool
    from .truth import margin_table, top_hours

    hourly, bt = out["hourly"], out["backtest"]
    import os
    for stale in ("02_clustering.png",):
        q = C.FIGURES / stale
        if q.exists():
            os.remove(q)
    mt = margin_table(hourly)
    th = top_hours(hourly)
    pdays = pd.read_csv(C.PROCESSED / "peak_days.csv")

    per_policy_budget = (
        bt.groupby(["policy", "budget"])
        .agg(
            peaks=("peaks_captured", "mean"),
            calls=("calls", "mean"),
            capturable=("peaks_capturable", "mean"),
        )
        .reset_index()
    )
    per_bp = (
        bt[bt["budget"] == 7]
        .pivot_table(index="base_period", columns="policy",
                     values="peaks_captured")
        .reset_index()
    )
    mean_peak_by_bp = mt.set_index("base_period")["mean_top5_mw"].to_dict()
    pool = class_a_ga_pool()

    return {
        "margins": mt[["base_period", "peak_1_mw", "peak_5_mw", "peak_6_mw",
                       "margin_5_6_mw", "margin_5_6_pct", "days_within_250mw",
                       "mean_top5_mw"]].to_dict("records"),
        "peak_hours": [
            {
                "base_period": r.base_period,
                "ts": r.ts.strftime("%Y-%m-%d %H:%M"),
                "rank": int(r.rank),
                "mw": float(r.ontario_demand_mw),
                "hour": int(r.hour_ending),
                "month": int(r.ts.month),
                "temp_c": round(float(r.temp_c), 1),
            }
            for r in th.itertuples()
        ],
        "peak_days_per_bp": pdays.groupby("base_period")["date"].nunique().to_dict(),
        "policy_budget": per_policy_budget.to_dict("records"),
        "per_base_period": per_bp.to_dict("records"),
        "sensitivity": sens.to_dict("records"),
        "mean_peak_by_bp": mean_peak_by_bp,
        "ga_pool": pool[pool["months_reported"] == 12][
            ["year", "class_a_ga_musd", "class_a_twh", "ga_rate_cad_mwh"]
        ].to_dict("records"),
        "model_scores": out["scores"].to_dict("records"),
        "hours_of_day": th["hour_ending"].value_counts().sort_index().to_dict(),
        "months": th["ts"].dt.month.value_counts().sort_index().to_dict(),
    }


def main() -> None:
    from .pipeline import run

    out = run()
    sens = pd.read_csv(C.PROCESSED / "sensitivity.csv")
    hourly, bt = out["hourly"], out["backtest"]
    import os
    for stale in ("02_clustering.png",):
        q = C.FIGURES / stale
        if q.exists():
            os.remove(q)

    fig_margin(hourly, C.FIGURES / "01_margin.png")
    fig_validation(C.FIGURES / "02_validation.png")
    fig_when(hourly, C.FIGURES / "03_when.png")
    fig_frontier(bt, C.FIGURES / "04_frontier.png")
    fig_sensitivity(sens, C.FIGURES / "05_sensitivity.png")

    data = export_dashboard_data(out, sens)
    (C.PROCESSED / "dashboard_data.json").write_text(
        json.dumps(data, indent=None, separators=(",", ":"), default=float)
    )
    print("figures:", [p.name for p in sorted(C.FIGURES.glob('*.png'))])
    print("dashboard json:",
          (C.PROCESSED / "dashboard_data.json").stat().st_size, "bytes")

    # Low-budget sensitivity: the regime a real plant operates in.
    from .pipeline import sensitivity as sens_fn
    low = sens_fn(budget=3)
    low.to_csv(C.PROCESSED / "sensitivity_budget3.csv", index=False)
    print("\n=== budget 3, net $ by forecast error ===")
    print(low.pivot(index="forecast_noise_c", columns="policy",
                    values="net_cad").to_string(float_format=lambda v: f"{v:,.0f}"))
    print("\n=== budget 3, peaks captured ===")
    print(low.pivot(index="forecast_noise_c", columns="policy",
                    values="peaks_captured").to_string(
        float_format=lambda v: f"{v:.2f}"))


if __name__ == "__main__":
    main()
