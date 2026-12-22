"""How much of the policy comparison is signal, and how much is 21 draws.

The backtest produces one number per base period per policy. There are 21 of
them. Reporting a mean difference without an interval would overstate what
that supports, so every headline comparison here carries a paired bootstrap
interval and a paired permutation p-value.

Pairing matters. Base periods differ enormously — a mild summer offers less to
every policy at once — so the quantity with any stability is the *difference*
between two policies within the same base period, not either policy's level.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def paired_bootstrap(
    backtest: pd.DataFrame,
    policy_a: str,
    policy_b: str,
    budget: int,
    metric: str = "net_cad",
    n_boot: int = 20_000,
    seed: int = 23,
) -> dict:
    """Bootstrap the within-base-period advantage of ``policy_a`` over ``b``.

    Base periods are resampled with replacement; both policies are carried
    together on each draw, so the interval reflects uncertainty about which
    *seasons* occur rather than noise applied to each policy independently.
    """
    at = backtest[backtest["budget"] == budget]
    wide = at.pivot_table(index="base_period", columns="policy", values=metric)
    if policy_a not in wide or policy_b not in wide:
        return {}
    diff = (wide[policy_a] - wide[policy_b]).dropna().to_numpy(dtype=float)
    n = diff.size
    if n == 0:
        return {}

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)

    # Paired permutation: under the null the sign of each difference is
    # exchangeable, so flipping signs at random gives the null distribution.
    signs = rng.choice([-1.0, 1.0], size=(n_boot, n))
    null = (diff * signs).mean(axis=1)
    observed = float(diff.mean())
    p_two_sided = float((np.abs(null) >= abs(observed)).mean())

    return {
        "policy_a": policy_a,
        "policy_b": policy_b,
        "budget": budget,
        "metric": metric,
        "n_base_periods": int(n),
        "mean_diff": observed,
        "median_diff": float(np.median(diff)),
        "ci_lo": float(np.percentile(means, 2.5)),
        "ci_hi": float(np.percentile(means, 97.5)),
        "p_value": p_two_sided,
        "win_rate": float((diff > 0).mean()),
        "n_wins": int((diff > 0).sum()),
        "n_losses": int((diff < 0).sum()),
    }


def comparison_table(
    backtest: pd.DataFrame,
    reference: str = "calendar",
    budgets: tuple[int, ...] = (1, 2, 3, 5, 7, 10),
    metric: str = "net_cad",
) -> pd.DataFrame:
    """Every policy against the status quo, at a range of budgets."""
    rows = []
    for budget in budgets:
        for policy in sorted(backtest["policy"].unique()):
            if policy in (reference, "oracle"):
                continue
            r = paired_bootstrap(backtest, policy, reference, budget, metric)
            if r:
                rows.append(r)
    return pd.DataFrame(rows)


def policy_levels(
    backtest: pd.DataFrame, budget: int, metric: str = "net_cad",
    n_boot: int = 20_000, seed: int = 29,
) -> pd.DataFrame:
    """Bootstrap interval around each policy's own mean, for reporting."""
    at = backtest[backtest["budget"] == budget]
    rng = np.random.default_rng(seed)
    rows = []
    for policy, g in at.groupby("policy"):
        v = g[metric].to_numpy(dtype=float)
        n = v.size
        if n == 0:
            continue
        means = v[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)
        rows.append(
            {
                "policy": policy,
                "budget": budget,
                "mean": float(v.mean()),
                "ci_lo": float(np.percentile(means, 2.5)),
                "ci_hi": float(np.percentile(means, 97.5)),
                "peaks": float(g["peaks_captured"].mean()),
                "calls": float(g["calls"].mean()),
            }
        )
    return pd.DataFrame(rows).sort_values("mean", ascending=False)


# --------------------------------------------------------------------------
# Model bake-off
# --------------------------------------------------------------------------
def model_bakeoff(daily: pd.DataFrame, base_periods: list[str]) -> pd.DataFrame:
    """Compare candidate day-ahead models on the same walk-forward split.

    A gradient-boosting model was used throughout; this checks that the choice
    earns its keep against a seasonal-climatology baseline and two standard
    alternatives, rather than asserting it.
    """
    from sklearn.dummy import DummyRegressor
    from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from .model import FEATURES, TARGET

    candidates = {
        "mean baseline": lambda: DummyRegressor(strategy="mean"),
        "ridge": lambda: make_pipeline(
            StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20))
        ),
        "random forest": lambda: RandomForestRegressor(
            n_estimators=250, min_samples_leaf=3, n_jobs=-1, random_state=7
        ),
        "gradient boosting": lambda: HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.06, min_samples_leaf=20,
            l2_regularization=1.0, early_stopping=False, random_state=7
        ),
    }

    d = daily.dropna(subset=[TARGET]).copy()
    rows = []
    for bp in sorted(base_periods):
        start = pd.Timestamp(year=int(bp.split("-")[0]), month=5, day=1)
        train = d[d["date"] < start]
        test = d[d["base_period"] == bp]
        if len(train) < 730 or test.empty:
            continue
        Xtr = train[FEATURES].astype(float)
        ytr = train[TARGET].astype(float)
        keep = Xtr.notna().all(axis=1)
        Xtr, ytr = Xtr[keep], ytr[keep]
        Xte = test[FEATURES].astype(float)
        yte = test[TARGET].astype(float)
        tek = Xte.notna().all(axis=1)
        Xte, yte = Xte[tek], yte[tek]
        if Xte.empty:
            continue
        for name, make in candidates.items():
            mdl = make()
            mdl.fit(Xtr, ytr)
            err = yte.to_numpy() - mdl.predict(Xte)
            rows.append(
                {
                    "base_period": bp,
                    "model": name,
                    "mae_mw": float(np.mean(np.abs(err))),
                    "rmse_mw": float(np.sqrt(np.mean(err**2))),
                }
            )
    out = pd.DataFrame(rows)
    return (
        out.groupby("model")
        .agg(mae_mw=("mae_mw", "mean"), rmse_mw=("rmse_mw", "mean"),
             n_base_periods=("base_period", "nunique"))
        .sort_values("mae_mw")
        .reset_index()
    )


def main() -> None:
    from . import config as C
    from .truth import complete_base_periods

    bt = pd.read_parquet(C.PROCESSED / "backtest.parquet")
    hourly = pd.read_parquet(C.PROCESSED / "hourly.parquet")
    daily = pd.read_parquet(C.PROCESSED / "daily.parquet")

    cmp = comparison_table(bt)
    cmp.to_csv(C.PROCESSED / "policy_comparison.csv", index=False)
    print("=== advantage over the calendar rule, net CAD/yr ===")
    print("  (paired bootstrap over base periods, 95% CI)")
    for r in cmp[cmp["policy_a"] == "optimal_stopping"].itertuples():
        star = "*" if r.p_value < 0.05 else " "
        print(f"  budget {r.budget:2d}: {r.mean_diff:+9,.0f}  "
              f"[{r.ci_lo:+9,.0f}, {r.ci_hi:+9,.0f}]  p={r.p_value:.3f}{star}  "
              f"wins {r.n_wins}/{r.n_base_periods}")

    for b in (3, 7):
        lv = policy_levels(bt, b)
        lv.to_csv(C.PROCESSED / f"policy_levels_budget{b}.csv", index=False)
        print(f"\n=== levels at budget {b} (95% CI) ===")
        for r in lv.itertuples():
            print(f"  {r.policy:18s} ${r.mean:>8,.0f}  "
                  f"[${r.ci_lo:>8,.0f}, ${r.ci_hi:>8,.0f}]  "
                  f"{r.peaks:.2f}/5 peaks, {r.calls:.1f} calls")

    bake = model_bakeoff(daily, complete_base_periods(hourly))
    bake.to_csv(C.PROCESSED / "model_bakeoff.csv", index=False)
    print("\n=== model bake-off (walk-forward, mean across base periods) ===")
    print(bake.to_string(index=False, float_format=lambda v: f"{v:,.1f}"))


if __name__ == "__main__":
    main()
