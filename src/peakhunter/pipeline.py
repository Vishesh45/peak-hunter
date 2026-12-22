"""End-to-end run: panels -> model -> probabilities -> policies -> dollars.

Exposed as one function so the whole chain can be re-run under different
assumptions, which is what the forecast-error sensitivity analysis needs.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config as C
from .model import walk_forward
from .policies import add_top_k_probability, build_decision_frame, evaluate
from .truth import complete_base_periods


def run(
    forecast_noise_c: float = 0.0,
    costs: C.CostModel = C.DEFAULT_COSTS,
    k_days: int = 5,
    seed: int = 7,
) -> dict:
    """Run the full chain and return the artefacts of one scenario."""
    hourly = pd.read_parquet(C.PROCESSED / "hourly.parquet")
    daily = pd.read_parquet(C.PROCESSED / "daily.parquet")
    bps = complete_base_periods(hourly)

    res = walk_forward(daily, bps, forecast_noise_c=forecast_noise_c, seed=seed)
    scored = sorted(res.predictions["base_period"].unique())
    dec = build_decision_frame(res.predictions, hourly, scored)
    dec = add_top_k_probability(dec, daily, res.scores, k=k_days)
    bt = evaluate(dec, hourly[hourly["base_period"].isin(bps)], costs=costs)
    return {
        "hourly": hourly,
        "daily": daily,
        "predictions": res.predictions,
        "scores": res.scores,
        "decisions": dec,
        "backtest": bt,
        "mae": res.mae,
    }


def sensitivity(
    noise_levels: tuple[float, ...] = (0.0, 1.0, 1.5, 2.5),
    budget: int = 7,
    costs: C.CostModel = C.DEFAULT_COSTS,
) -> pd.DataFrame:
    """How much of the result survives realistic weather-forecast error.

    Same-day weather features are perturbed before scoring. A day-ahead
    maximum-temperature forecast in southern Ontario carries a mean absolute
    error near 1.5 C, so that column is the honest operating point; 0 C is the
    unattainable ceiling and 2.5 C is a bad forecast day.
    """
    rows = []
    for noise in noise_levels:
        out = run(forecast_noise_c=noise, costs=costs)
        bt = out["backtest"]
        at = bt[bt["budget"] == budget]
        g = at.groupby("policy").agg(
            peaks_captured=("peaks_captured", "mean"),
            net_cad=("net_cad", "mean"),
            calls=("calls", "mean"),
        )
        for policy, r in g.iterrows():
            rows.append(
                {
                    "forecast_noise_c": noise,
                    "policy": policy,
                    "mae_mw": out["mae"],
                    "peaks_captured": r["peaks_captured"],
                    "net_cad": r["net_cad"],
                    "calls": r["calls"],
                }
            )
    return pd.DataFrame(rows)


def headline(out: dict, budget: int = 7) -> dict:
    """The numbers that go in the README, computed in one place."""
    from .economics import class_a_ga_pool
    from .truth import characterise, margin_table

    hourly = out["hourly"]
    bt = out["backtest"]
    facts = characterise(hourly)
    mt = margin_table(hourly)
    pool = class_a_ga_pool()
    pdays = pd.read_csv(C.PROCESSED / "peak_days.csv")
    per_bp_days = pdays.groupby("base_period")["date"].nunique()

    at = bt[bt["budget"] == budget].groupby("policy")
    summary = at.agg(
        peaks=("peaks_captured", "mean"),
        net=("net_cad", "mean"),
        calls=("calls", "mean"),
    ).to_dict("index")

    best = (
        bt.groupby(["policy", "budget"])["net_cad"].mean().reset_index()
    )
    best_rows = best.loc[best.groupby("policy")["net_cad"].idxmax()]

    return {
        "n_base_periods": facts["n_base_periods"],
        "median_margin_5_6_mw": float(mt["margin_5_6_mw"].median()),
        "median_margin_5_6_pct": float(mt["margin_5_6_pct"].median()),
        "median_days_within_250mw": float(mt["days_within_250mw"].median()),
        "median_days_within_500mw": float(mt["days_within_500mw"].median()),
        "mean_peak_days_per_bp": float(per_bp_days.mean()),
        "median_peak_days_per_bp": float(per_bp_days.median()),
        "single_day_base_periods": int((per_bp_days == 1).sum()),
        "share_in_window": facts["share_in_curtailment_window"],
        "share_workday": facts["share_workday"],
        "share_summer": facts["share_summer_jun_sep"],
        "model_mae_mw": out["mae"],
        "mean_class_a_pool_musd": float(
            pool[pool["months_reported"] == 12]["class_a_ga_musd"].mean()
        ),
        "saving_per_captured_hour_cad": float(
            bt["saving_per_hour_cad"].mean()
        ),
        "at_budget": budget,
        "by_policy": summary,
        "best_by_policy": {
            r["policy"]: {"budget": int(r["budget"]), "net": float(r["net_cad"])}
            for _, r in best_rows.iterrows()
        },
    }


def main() -> None:
    out = run()
    out["decisions"].to_parquet(C.PROCESSED / "decisions.parquet", index=False)
    out["backtest"].to_parquet(C.PROCESSED / "backtest.parquet", index=False)
    out["scores"].to_csv(C.PROCESSED / "model_scores.csv", index=False)

    sens = sensitivity()
    sens.to_csv(C.PROCESSED / "sensitivity.csv", index=False)

    hl = headline(out)
    (C.PROCESSED / "headline.json").write_text(json.dumps(hl, indent=2, default=float))

    print("=== headline ===")
    for k, v in hl.items():
        if not isinstance(v, dict):
            print(f"  {k}: {v}")
    print("\n=== by policy at budget 7 ===")
    for p, r in hl["by_policy"].items():
        print(f"  {p:15s} peaks={r['peaks']:.2f}/5  calls={r['calls']:.1f}  "
              f"net=${r['net']:,.0f}")
    print("\n=== best budget per policy ===")
    for p, r in hl["best_by_policy"].items():
        print(f"  {p:15s} budget={r['budget']:2d}  net=${r['net']:,.0f}")
    print("\n=== forecast-error sensitivity (budget 7) ===")
    piv = sens.pivot(index="forecast_noise_c", columns="policy", values="net_cad")
    print(piv.to_string(float_format=lambda v: f"{v:,.0f}"))
    print("\nmodel MAE by noise level:")
    print(sens.groupby("forecast_noise_c")["mae_mw"].first().to_string(
        float_format=lambda v: f"{v:,.0f}"))


if __name__ == "__main__":
    main()
