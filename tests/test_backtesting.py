import pandas as pd
import pytest

from demandiq.backtesting import backtest_horizon


def history(days=130):
    return pd.DataFrame({
        "date": pd.date_range("2025-01-01", periods=days),
        "store_id": "S1",
        "product_id": "P1",
        "sales": [10 if i % 10 == 0 else 0 for i in range(days)],
    })


@pytest.mark.parametrize("horizon", [7, 14, 30, 90])
def test_requested_horizon(horizon):
    scored, metrics = backtest_horizon(history(), horizon)
    assert len(scored) == horizon
    assert scored["forecast_step"].tolist() == list(range(1, horizon + 1))
    assert (scored["date"] > scored["origin"]).all()
    assert metrics["coverage"] == 1


def test_holdout_sales_do_not_change_predictions():
    frame = history()
    original, _ = backtest_horizon(frame, 14)
    frame.loc[frame.index[-14:], "sales"] = 999
    changed, _ = backtest_horizon(frame, 14)
    pd.testing.assert_series_equal(original["prediction"], changed["prediction"])
    assert not original["sales"].equals(changed["sales"])


def test_short_series_is_reported_as_excluded():
    frame = history()
    short = frame.tail(20).assign(product_id="P2")
    _, metrics = backtest_horizon(pd.concat([frame, short]), 14)
    assert metrics["eligible_series"] == 1
    assert metrics["total_series"] == 2
    assert metrics["coverage"] == 0.5


def test_zero_actual_demand_has_undefined_wape():
    _, metrics = backtest_horizon(history().assign(sales=0), 14)
    assert pd.isna(metrics["wape"])
    assert metrics["mae"] == 0


def test_insufficient_history_is_rejected():
    with pytest.raises(ValueError, match="No series"):
        backtest_horizon(history(30), 14)


@pytest.mark.parametrize("horizon", [0, -1, True, 1.5])
def test_invalid_horizon(horizon):
    with pytest.raises(ValueError, match="positive integer"):
        backtest_horizon(history(), horizon)
