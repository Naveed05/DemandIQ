from io import BytesIO

import pandas as pd
import pytest

from demandiq.backtesting import backtest_horizon
from demandiq.data import validate_inventory_frame, validate_sales_frame
from demandiq.forecasting import forecast_demand
from demandiq.inventory import overstock_status, reorder_recommendation
from demandiq.uploads import map_columns, read_upload


@pytest.mark.parametrize("suffix", ["csv", "xlsx"])
def test_upload_forecast_and_inventory_workflow(suffix):
    supplied = pd.DataFrame({
        "Day": pd.date_range("2025-01-01", periods=130).strftime("%Y-%m-%d"),
        "Shop": "001",
        "Item": "0002",
        "Quantity": [12 if day % 10 == 0 else 0 for day in range(130)],
    })
    stream = BytesIO()
    if suffix == "csv":
        stream.write(supplied.to_csv(index=False).encode())
    else:
        supplied.to_excel(stream, index=False, engine="openpyxl")
    sales = validate_sales_frame(map_columns(read_upload(stream, f"sales.{suffix}"), {
        "date": "Day", "store_id": "Shop", "product_id": "Item", "sales": "Quantity"
    }))
    scored, metrics = backtest_horizon(sales, 90)
    assert len(scored) == 90
    assert metrics["coverage"] == 1
    future = forecast_demand(sales, 90)
    assert future["store_id"].eq("001").all()
    assert future["product_id"].eq("0002").all()
    stock = validate_inventory_frame(pd.DataFrame({
        "store_id": ["001"], "product_id": ["0002"], "current_stock": [0],
    }))
    lead_time_demand = future.loc[future["forecast_step"] <= 14, "prediction"].sum()
    plan = reorder_recommendation(
        average_daily_demand=lead_time_demand / 14,
        lead_time_days=14,
        current_stock=stock.loc[0, "current_stock"],
        safety_stock_days=0,
        demand_std_dev=0,
        service_level_z=0,
    )
    assert plan["reorder_required"]
    assert plan["order_quantity"] >= lead_time_demand - 1
    assert overstock_status(lead_time_demand / 14, 1000, 60) != "Normal"
