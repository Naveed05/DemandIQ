import pandas as pd
import pytest

from demandiq.forecasting import forecast_demand
from demandiq.uncertainty import attach_intervals, calibrate_intervals


def history(days=130):
    return pd.DataFrame({
        "date": pd.date_range("2025-01-01", periods=days),
        "store_id": "S1",
        "product_id": "P1",
        "sales": [10 if i % 10 == 0 else 0 for i in range(days)],
    })


@pytest.mark.parametrize("horizon", [7, 14, 30, 90])
def test_interval_calibration_and_independent_coverage(horizon):
    sales = history(3 * horizon + 40)
    radii, metrics = calibrate_intervals(sales, horizon)
    assert radii.loc[0, "calibration_points"] == 2 * horizon
    assert metrics["validation_points"] == horizon
    assert 0 <= metrics["observed_coverage"] <= 1
    future = attach_intervals(forecast_demand(sales, horizon), radii)
    assert len(future) == horizon
    assert (future["lower"] >= 0).all()
    assert (future["lower"] <= future["prediction"]).all()
    assert (future["upper"] >= future["prediction"]).all()


def test_final_holdout_cannot_change_calibration_radius():
    sales = history()
    original, _ = calibrate_intervals(sales, 14)
    sales.loc[sales.index[-14:], "sales"] = 1000
    changed, metrics = calibrate_intervals(sales, 14)
    pd.testing.assert_series_equal(original["interval_radius"], changed["interval_radius"])
    assert metrics["observed_coverage"] == 0


def test_missing_calibration_is_not_replaced_with_zero_width():
    sales = history()
    radii, _ = calibrate_intervals(sales, 14)
    prediction = forecast_demand(sales, 14).assign(product_id="P2")
    enriched = attach_intervals(prediction, radii)
    assert enriched["lower"].isna().all()
    assert enriched["upper"].isna().all()


def test_short_history_rejected():
    with pytest.raises(ValueError, match="sufficient|Insufficient"):
        calibrate_intervals(history(40), 14)


def test_zero_demand_has_zero_width_and_full_coverage():
    radii, metrics = calibrate_intervals(history().assign(sales=0), 14)
    assert radii.loc[0, "interval_radius"] == 0
    assert metrics["observed_coverage"] == 1
