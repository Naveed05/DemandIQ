"""Fixed-origin evaluation of the actual future forecasting policy."""

from __future__ import annotations

import numpy as np
import pandas as pd

from demandiq.features import make_features
from demandiq.forecasting import forecast_demand

KEYS = ["store_id", "product_id"]


def backtest_horizon(
    frame: pd.DataFrame, horizon_days: int = 14
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Evaluate a common cutoff using only pre-cutoff observations.

    Only series with at least 29 training days and a complete holdout are
    scored. Report coverage so excluded series cannot silently inflate results.
    WAPE is undefined (NaN) when total actual demand is zero.
    """
    if isinstance(horizon_days, bool) or not isinstance(horizon_days, int) or horizon_days < 1:
        raise ValueError("horizon_days must be a positive integer")
    data = make_features(frame)
    end = data["date"].max()
    origin = end - pd.Timedelta(days=horizon_days)
    train_parts = []
    actual_parts = []
    total = data.groupby(KEYS).ngroups
    for _, group in data.groupby(KEYS, sort=False):
        train = group.loc[group["date"] <= origin]
        actual = group.loc[group["date"] > origin]
        if len(train) < 29 or len(actual) != horizon_days:
            continue
        if train["date"].max() != origin or actual["date"].max() != end:
            continue
        train_parts.append(train)
        actual_parts.append(actual)
    if not train_parts:
        raise ValueError("No series has sufficient training history and complete holdout")
    training = pd.concat(train_parts, ignore_index=True)
    actuals = pd.concat(actual_parts, ignore_index=True)
    predictions = forecast_demand(training, horizon_days=horizon_days)
    scored = predictions.merge(
        actuals[["date", *KEYS, "sales"]],
        on=["date", *KEYS],
        validate="one_to_one",
    )
    if len(scored) != len(actuals) or len(scored) != len(predictions):
        raise RuntimeError("Forecast and holdout dates do not align")
    scored["origin"] = origin
    error = scored["prediction"] - scored["sales"]
    denominator = float(scored["sales"].sum())
    metrics = {
        "mae": float(error.abs().mean()),
        "rmse": float(np.sqrt(error.pow(2).mean())),
        "wape": float(error.abs().sum() / denominator) if denominator else float("nan"),
        "eligible_series": float(len(train_parts)),
        "total_series": float(total),
        "coverage": len(train_parts) / total,
        "horizon_days": float(horizon_days),
    }
    return scored, metrics
