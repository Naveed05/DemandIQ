"""Empirical daily forecast intervals with a separate chronological coverage check."""

from __future__ import annotations

import numpy as np
import pandas as pd

from demandiq.backtesting import KEYS, backtest_horizon
from demandiq.data import validate_sales_frame


def calibrate_intervals(
    frame: pd.DataFrame, horizon_days: int, level: float = 0.9
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Estimate per-SKU residual radii from two non-overlapping earlier holdouts.

    The most recent complete horizon is exclusively for measuring coverage.
    Only SKUs represented in both calibration windows and the recent test are
    included. Pooled daily errors give descriptive marginal intervals, not a
    guarantee for a particular day, cumulative total, or future distribution.
    """
    if isinstance(horizon_days, bool) or not isinstance(horizon_days, int) or horizon_days < 1:
        raise ValueError("horizon_days must be a positive integer")
    if not 0 < level < 1:
        raise ValueError("level must be between zero and one")
    sales = validate_sales_frame(frame)
    end = sales["date"].max()
    calibration = []
    # Two disjoint blocks preceding the untouched latest test block.
    for offset in (2, 1):
        cutoff = end - pd.Timedelta(days=offset * horizon_days)
        earlier = sales.loc[sales["date"] <= cutoff]
        if earlier.empty or earlier["date"].max() != cutoff:
            raise ValueError("Insufficient dated history for interval calibration")
        scored, _ = backtest_horizon(earlier, horizon_days)
        scored["absolute_error"] = (scored["sales"] - scored["prediction"]).abs()
        calibration.append(scored)
    residuals = pd.concat(calibration, ignore_index=True)
    rows = []
    for key, group in residuals.groupby(KEYS, sort=False):
        if group["origin"].nunique() != 2 or len(group) != 2 * horizon_days:
            continue
        # Conservative empirical order statistic (no interpolation).
        errors = np.sort(group["absolute_error"].to_numpy(dtype=float))
        rank = min(len(errors), int(np.ceil((len(errors) + 1) * level)))
        rows.append({
            **dict(zip(KEYS, key, strict=True)),
            "interval_radius": float(errors[rank - 1]),
            "calibration_points": len(errors),
        })
    if not rows:
        raise ValueError("No series has two complete prior calibration windows")
    latest, _ = backtest_horizon(sales, horizon_days)
    radii = pd.DataFrame(rows)
    checked = latest.merge(radii, on=KEYS, how="inner", validate="many_to_one")
    if checked.empty:
        raise ValueError("No calibrated series has a complete independent holdout")
    checked["lower"] = (checked["prediction"] - checked["interval_radius"]).clip(lower=0)
    checked["upper"] = checked["prediction"] + checked["interval_radius"]
    checked["covered"] = checked["sales"].between(checked["lower"], checked["upper"])
    summary = checked.groupby(KEYS, as_index=False).agg(
        interval_radius=("interval_radius", "first"),
        calibration_points=("calibration_points", "first"),
        validation_points=("covered", "size"),
        observed_coverage=("covered", "mean"),
    )
    metrics = {
        "nominal_level": float(level),
        "observed_coverage": float(checked["covered"].mean()),
        "mean_interval_width": float((checked["upper"] - checked["lower"]).mean()),
        "validated_series": float(len(summary)),
        "total_series": float(sales.groupby(KEYS).ngroups),
        "validation_points": float(len(checked)),
    }
    return summary, metrics


def attach_intervals(forecast: pd.DataFrame, calibration: pd.DataFrame) -> pd.DataFrame:
    """Attach intervals without fabricating bounds for unvalidated series."""
    result = forecast.merge(calibration, on=KEYS, how="left", validate="many_to_one")
    result["lower"] = (result["prediction"] - result["interval_radius"]).clip(lower=0)
    result["upper"] = result["prediction"] + result["interval_radius"]
    return result
