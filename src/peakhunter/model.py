"""Day-ahead prediction of Ontario's daily peak demand.

The decision a plant faces is made one day at a time with only information
available that morning, so the model is fitted walk-forward: to score base
period *k* it may use base periods 1..k-1 and nothing later. Predicting the
level of tomorrow's peak is the honest target; whether that level turns out
to rank in the base period's top five depends on days that have not happened
yet, which is why the ranking decision is left to :mod:`peakhunter.policies`.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error

from . import config as C

#: Weather features describing the day being decided. In live use these come
#: from a weather forecast, so they carry forecast error; ``forecast_noise_c``
#: injects that error to test how much the results depend on perfect weather.
FORECAST_FEATURES = [
    "temp_max",
    "temp_mean",
    "humidex_max",
    "rh_mean",
    "cdd",
    "cdd_3d",
    "cdd_7d",
    "temp_max_7d",
]

#: Features already observed when the call is made.
KNOWN_FEATURES = [
    "temp_max_lag1",
    "temp_max_lag2",
    "temp_max_lag3",
    "peak_mw_lag1",
    "peak_mw_lag2",
    "peak_mw_lag3",
    "peak_mw_30d",
    "dow",
    "month",
    "doy",
    "is_workday",
    "is_holiday",
    "is_weekend",
]

FEATURES = FORECAST_FEATURES + KNOWN_FEATURES
TARGET = "peak_mw"


@dataclass
class WalkForwardResult:
    """Per-day out-of-sample predictions plus fit diagnostics."""

    predictions: pd.DataFrame
    scores: pd.DataFrame
    importances: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def mae(self) -> float:
        p = self.predictions.dropna(subset=["y_true", "y_pred"])
        return float(mean_absolute_error(p["y_true"], p["y_pred"]))


def _apply_forecast_noise(
    X: pd.DataFrame, sigma_c: float, rng: np.random.Generator
) -> pd.DataFrame:
    """Perturb same-day weather features to mimic forecast error.

    A day-ahead maximum-temperature forecast in this region carries a mean
    absolute error of roughly 1.5 C. Temperature-derived features are shifted
    by one shared draw per day so the perturbation stays internally
    consistent rather than cancelling out across correlated columns.
    """
    if sigma_c <= 0:
        return X
    out = X.copy()
    shift = rng.normal(0.0, sigma_c, size=len(out))
    for col in ("temp_max", "temp_mean", "temp_max_7d"):
        if col in out:
            out[col] = out[col] + shift
    if "humidex_max" in out:
        out["humidex_max"] = out["humidex_max"] + 1.3 * shift
    # Cooling-degree features inherit the shift and stay non-negative.
    if "cdd" in out:
        out["cdd"] = (out["cdd"] + shift).clip(lower=0)
    for col, days in (("cdd_3d", 3), ("cdd_7d", 7)):
        if col in out:
            out[col] = (out[col] + shift * days).clip(lower=0)
    return out


def walk_forward(
    daily: pd.DataFrame,
    test_base_periods: list[str],
    min_train_days: int = 730,
    forecast_noise_c: float = 0.0,
    seed: int = 7,
) -> WalkForwardResult:
    """Fit and score one model per test base period, training only on the past."""
    rng = np.random.default_rng(seed)
    d = daily.dropna(subset=[TARGET]).copy()
    preds, scores, imps = [], [], []

    for bp in sorted(test_base_periods):
        start = pd.Timestamp(year=int(bp.split("-")[0]), month=5, day=1)
        train = d[d["date"] < start]
        test = d[d["base_period"] == bp]
        if len(train) < min_train_days or test.empty:
            continue

        Xtr = train[FEATURES].astype(float)
        ytr = train[TARGET].astype(float)
        keep = Xtr.notna().all(axis=1)
        Xtr, ytr = Xtr[keep], ytr[keep]

        Xte = _apply_forecast_noise(test[FEATURES].astype(float), forecast_noise_c, rng)

        mdl = HistGradientBoostingRegressor(
            max_iter=400,
            learning_rate=0.06,
            max_depth=None,
            max_leaf_nodes=31,
            min_samples_leaf=20,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=seed,
        )
        mdl.fit(Xtr, ytr)
        yhat = mdl.predict(Xte)

        preds.append(
            pd.DataFrame(
                {
                    "date": test["date"].to_numpy(),
                    "base_period": bp,
                    "y_true": test[TARGET].to_numpy(),
                    "y_pred": yhat,
                    "peak_hour_ending": test["peak_hour_ending"].to_numpy(),
                    "temp_max": test["temp_max"].to_numpy(),
                    "is_workday": test["is_workday"].to_numpy(),
                    "month": test["month"].to_numpy(),
                }
            )
        )
        err = test[TARGET].to_numpy() - yhat
        scores.append(
            {
                "base_period": bp,
                "n_train_days": int(len(Xtr)),
                "n_test_days": int(len(test)),
                "mae_mw": float(np.mean(np.abs(err))),
                "rmse_mw": float(np.sqrt(np.mean(err**2))),
                "bias_mw": float(np.mean(err)),
                "mape_pct": float(
                    100 * np.mean(np.abs(err) / test[TARGET].to_numpy())
                ),
            }
        )

    if not preds:
        raise RuntimeError("no base period had enough training history")

    return WalkForwardResult(
        predictions=pd.concat(preds, ignore_index=True),
        scores=pd.DataFrame(scores),
        importances=pd.DataFrame(imps),
    )


def main() -> None:
    daily = pd.read_parquet(C.PROCESSED / "daily.parquet")
    from .truth import complete_base_periods

    hourly = pd.read_parquet(C.PROCESSED / "hourly.parquet")
    bps = complete_base_periods(hourly)
    res = walk_forward(daily, bps)
    res.predictions.to_parquet(C.PROCESSED / "predictions.parquet", index=False)
    res.scores.to_csv(C.PROCESSED / "model_scores.csv", index=False)
    print(res.scores.to_string(index=False, float_format=lambda v: f"{v:,.1f}"))
    print(f"\npooled out-of-sample MAE: {res.mae:,.0f} MW")
    summer = res.predictions[res.predictions["month"].isin([6, 7, 8, 9])]
    print(
        "summer-only MAE: "
        f"{mean_absolute_error(summer['y_true'], summer['y_pred']):,.0f} MW"
    )


if __name__ == "__main__":
    main()
