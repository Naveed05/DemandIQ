"""Streamlit dashboard for DemandIQ demand forecasting and inventory planning."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from demandiq import __version__
from demandiq.backtesting import backtest_horizon
from demandiq.benchmark import build_benchmark_report, build_benchmark_summary
from demandiq.data import validate_inventory_frame, validate_sales_frame
from demandiq.forecasting import forecast_demand
from demandiq.inventory import overstock_status, reorder_recommendation
from demandiq.uncertainty import attach_intervals, calibrate_intervals
from demandiq.uploads import map_columns, read_upload
from scripts.make_demo_data import generate_demo_sales


@st.cache_data(show_spinner=False, max_entries=8)
def cached_evaluation(
    sales_frame: pd.DataFrame, validation_window: int
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Cache validation predictions and metrics for unchanged data/settings."""
    return backtest_horizon(sales_frame, horizon_days=validation_window)


@st.cache_data(show_spinner=False, max_entries=8)
def cached_future_forecast(
    sales_frame: pd.DataFrame, horizon_window: int
) -> pd.DataFrame:
    """Cache adaptive future forecasts for unchanged data and horizon."""
    return forecast_demand(sales_frame, horizon_days=horizon_window)


@st.cache_data(show_spinner=False, max_entries=8)
def cached_benchmark_report(
    sales_frame: pd.DataFrame, validation_window: int
) -> tuple[dict[str, object], pd.DataFrame, pd.DataFrame]:
    """Cache benchmark outputs for unchanged data and validation settings."""
    return build_benchmark_report(sales_frame, validation_days=validation_window)

@st.cache_data(show_spinner=False, max_entries=8)
def cached_intervals(sales_frame: pd.DataFrame, horizon_window: int):
    """Estimate uncertainty only when requested, with an independent coverage check."""
    return calibrate_intervals(sales_frame, horizon_window)


def mapped_upload(upload, fields: list[str], prefix: str) -> pd.DataFrame:
    """Let users map source headers to the canonical schema."""
    frame = read_upload(upload, upload.name)
    columns = list(frame.columns)
    if len(columns) < len(fields):
        raise ValueError("The uploaded table has too few columns.")
    mapping = {}
    with st.sidebar.expander(f"{prefix} column mapping", expanded=True):
        for field in fields:
            mapping[field] = st.selectbox(
                field, columns, index=columns.index(field) if field in columns else None,
                key=f"{prefix}_{field}",
            )
    if any(value is None for value in mapping.values()):
        raise ValueError("Select a source column for every required field.")
    return map_columns(frame, mapping)


st.set_page_config(page_title="DemandIQ | Retail Intelligence", page_icon="📦", layout="wide")
st.title("📦 DemandIQ")
st.caption("Retail demand forecasting · Model evaluation · Inventory replenishment")

with st.sidebar:
    st.header("Data")
    uploaded_file = st.file_uploader(
        "Daily sales CSV or Excel",
        type=["csv", "xlsx"],
        help="Required: date, store_id, product_id, sales. Include every calendar day per SKU.",
    )
    inventory_file = st.file_uploader(
        "Optional inventory CSV or Excel",
        type=["csv", "xlsx"],
        help="Required: store_id, product_id, current_stock. One unique row per store/SKU.",
    )
    st.download_button(
        "Download sales template",
        pd.DataFrame({
            "date": pd.date_range("2026-01-01", periods=240, freq="D"),
            "store_id": "S1",
            "product_id": "P1",
            "sales": [4 + day % 7 for day in range(240)],
        }).to_csv(index=False),
        file_name="sales_template.csv",
        mime="text/csv",
    )
    st.download_button(
        "Download inventory template",
        "store_id,product_id,current_stock\nS1,P1,20\n",
        file_name="inventory_template.csv",
        mime="text/csv",
    )
    st.divider()
    st.header("Forecast settings")
    days = st.slider("Demo history (days)", 90, 365, 240, 15)
    validation_days = st.slider("One-step benchmark window (days)", 7, 56, 28, 7)
    forecast_horizon = st.selectbox("Forecast horizon (days)", [7, 14, 30, 90], index=1)
    show_intervals = st.checkbox(
        "Estimate daily forecast uncertainty", value=False,
        help="Uses two earlier non-overlapping calibration windows and a separate test window.",
    )
    st.divider()
    st.header("Inventory policy")
    lead_time = st.slider("Supplier lead time (days)", 1, 30, 7)
    max_cover_days = st.slider("Maximum stock cover (days)", 7, 180, 60, 1)
    safety_days = st.slider("Extra safety buffer (days)", 0, 14, 3)
    service_level_z = st.select_slider(
        "Variability buffer multiplier",
        options=[0.0, 0.84, 1.04, 1.28, 1.65, 2.05, 2.33],
        value=1.65,
        help="Approximate z multiplier. This is a planning assumption, not a guaranteed service level.",
    )
    fallback_stock = st.number_input(
        "Fallback stock per SKU (if inventory file is absent)",
        min_value=0,
        value=50,
        step=1,
    )

try:
    if uploaded_file is not None:
        sales = validate_sales_frame(
            mapped_upload(uploaded_file, ["date", "store_id", "product_id", "sales"], "Sales")
        )
        data_label = "Uploaded sales data"
    else:
        sales = generate_demo_sales(days=days)
        data_label = "Synthetic demonstration data"

    planning_forecast = cached_future_forecast(sales, max(forecast_horizon, lead_time))
    future_forecast = planning_forecast.loc[
        planning_forecast["forecast_step"] <= forecast_horizon
    ].copy()
except (ValueError, TypeError, pd.errors.ParserError) as exc:
    st.error(f"Could not prepare the analysis: {exc}")
    st.stop()

st.caption(f"Data source: **{data_label}** · {sales['store_id'].nunique()} locations · "
           f"{sales['product_id'].nunique()} products · {len(sales):,} daily rows")

if sales.groupby(["store_id", "product_id"])["date"].max().nunique() > 1:
    st.warning(
        "SKU histories end on different dates. Forecasts and lead-time plans start after "
        "each SKU's last recorded day; refresh stale histories before interpreting totals."
    )

interval_metrics = None
interval_calibration = None
if show_intervals:
    try:
        with st.spinner("Estimating and checking historical forecast uncertainty..."):
            interval_calibration, interval_metrics = cached_intervals(sales, forecast_horizon)
            future_forecast = attach_intervals(future_forecast, interval_calibration)
    except ValueError as exc:
        st.warning(f"Forecast uncertainty unavailable: {exc}")

evaluation_predictions = None
try:
    evaluation_predictions, evaluation_metrics = cached_evaluation(sales, forecast_horizon)
except ValueError as exc:
    st.warning(f"Horizon evaluation unavailable: {exc}")
else:
    model_wape = evaluation_metrics["wape"]
    metric_cols = st.columns(4)
    metric_cols[0].metric("Adaptive MAE", f"{evaluation_metrics['mae']:.2f} units")
    metric_cols[1].metric("Adaptive RMSE", f"{evaluation_metrics['rmse']:.2f} units")
    metric_cols[2].metric("Adaptive WAPE", "N/A" if pd.isna(model_wape) else f"{model_wape:.1%}")
    metric_cols[3].metric("Series coverage", f"{evaluation_metrics['coverage']:.1%}")
    st.caption(
        f"Fixed-origin {forecast_horizon}-day holdout: "
        f"{int(evaluation_metrics['eligible_series'])} of "
        f"{int(evaluation_metrics['total_series'])} series scored. "
        "No holdout sales are used to generate predictions."
    )

if uploaded_file is None:
    st.info(
        "Demo mode uses synthetic data. It is useful for exploring the workflow, "
        "not evidence of real-world forecasting accuracy."
    )
else:
    st.info(
        "Dashboard validation uses a fixed-origin holdout matching the forecast horizon. "
        "Future forecasts use a per-SKU adaptive policy from full history: Random Forest is "
        "recursive for smooth/erratic demand, Croston SBA is used for intermittent/lumpy "
        "demand, and no-demand histories receive zero forecasts."
    )

tab_forecast, tab_inventory, tab_method = st.tabs(
    ["Demand forecast", "Inventory intelligence", "Method & assumptions"]
)

with tab_forecast:
    trend_col, validation_col = st.columns([1.25, 1])
    with trend_col:
        st.subheader("Historical demand")
        daily = sales.groupby("date", as_index=False)["sales"].sum()
        st.plotly_chart(
            px.line(daily, x="date", y="sales", title="Total daily units sold"),
            use_container_width=True,
        )
    with validation_col:
        st.subheader("Validation performance")
        if evaluation_predictions is not None:
            comparison = evaluation_predictions.groupby("date", as_index=False)[
                ["sales", "prediction"]
            ].sum().rename(columns={"sales": "Actual", "prediction": "Adaptive forecast"})
            long_comparison = comparison.melt(
                id_vars="date", var_name="series", value_name="units"
            )
            st.plotly_chart(
                px.line(long_comparison, x="date", y="units", color="series"),
                use_container_width=True,
            )
        else:
            st.info("More historical data is needed to score this horizon.")

    if evaluation_predictions is not None:
        st.download_button(
            "Download horizon evaluation predictions",
            evaluation_predictions.to_csv(index=False).encode("utf-8"),
            file_name="demandiq_horizon_predictions.csv",
            mime="text/csv",
        )
        st.download_button(
            "Download horizon evaluation metrics",
            pd.DataFrame([{"horizon_days": forecast_horizon, **evaluation_metrics}])
            .to_csv(index=False).encode("utf-8"),
            file_name="demandiq_horizon_metrics.csv",
            mime="text/csv",
        )

    st.subheader(f"Adaptive future demand · next {forecast_horizon} days")
    future_daily = future_forecast.groupby("date", as_index=False)["prediction"].sum()
    future_daily = future_daily.rename(columns={"prediction": "forecast_units"})
    st.plotly_chart(
        px.line(future_daily, x="date", y="forecast_units", markers=True,
                title="Adaptive forecasts across all store/product series"),
        use_container_width=True,
    )
    if interval_metrics is not None:
        st.subheader("Empirical daily forecast intervals")
        coverage = interval_metrics["observed_coverage"]
        st.caption(
            f"Nominal level: {interval_metrics['nominal_level']:.0%} · "
            f"Independent holdout coverage: {coverage:.1%} · "
            f"{int(interval_metrics['validated_series'])} of "
            f"{int(interval_metrics['total_series'])} series covered by calibration · "
            f"{int(interval_metrics['validation_points'])} test predictions."
        )
        if coverage < interval_metrics["nominal_level"]:
            st.warning("Observed coverage is below the nominal level. Treat bounds cautiously.")
        st.caption(
            "These are per-SKU marginal daily intervals, not a guarantee or a range for "
            "aggregated demand. Missing bounds indicate insufficient calibration history."
        )
        st.dataframe(interval_calibration, use_container_width=True, hide_index=True)
    method_mix = (
        future_forecast[["store_id", "product_id", "forecast_method"]]
        .drop_duplicates()
        .groupby("forecast_method", as_index=False)
        .size()
        .rename(columns={"size": "sku_count"})
    )
    st.caption("Forecast method selected per SKU from its full available history.")
    st.dataframe(method_mix, use_container_width=True, hide_index=True)
    st.dataframe(future_forecast, use_container_width=True, hide_index=True)
    st.download_button(
        "Download future forecasts",
        data=future_forecast.to_csv(index=False).encode("utf-8"),
        file_name="demandiq_future_forecasts.csv",
        mime="text/csv",
    )

with tab_inventory:
    st.subheader("SKU-level replenishment recommendations")
    st.write(
        "Recommendations combine forecasted lead-time demand, a days-of-demand safety buffer, "
        "and recent demand variability. They are estimates based on the inputs below."
    )
    if inventory_file is not None:
        try:
            inventory = validate_inventory_frame(
                mapped_upload(
                    inventory_file, ["store_id", "product_id", "current_stock"], "Inventory"
                )
            )
            stock_source = "uploaded inventory"
        except (ValueError, TypeError, pd.errors.ParserError) as exc:
            st.error(f"Invalid inventory file: {exc}")
            st.stop()
    else:
        inventory = pd.DataFrame(columns=["store_id", "product_id", "current_stock"])
        stock_source = "fallback scenario value"

    sku_summary = sales.groupby(["store_id", "product_id"], as_index=False).agg(
        average_daily_demand=("sales", "mean"),
        demand_std_dev=("sales", lambda values: values.tail(28).std(ddof=0)),
    )
    lead_demand = (
        planning_forecast.loc[planning_forecast["forecast_step"] <= lead_time]
        .groupby(["store_id", "product_id"], as_index=False)["prediction"].sum()
        .rename(columns={"prediction": "forecast_lead_time_demand"})
    )
    sku_summary = sku_summary.merge(
        lead_demand, on=["store_id", "product_id"], how="left", validate="one_to_one"
    )
    if not inventory.empty:
        known_skus = sku_summary[["store_id", "product_id"]].drop_duplicates()
        unmatched_inventory = inventory.merge(
            known_skus, on=["store_id", "product_id"], how="left", indicator=True
        )
        unmatched_count = int(unmatched_inventory["_merge"].eq("left_only").sum())
        if unmatched_count:
            st.warning(
                f"{unmatched_count} inventory row(s) do not match a store/SKU in the "
                "sales data and will not appear in the replenishment plan."
            )
    sku_summary = sku_summary.merge(
        inventory, on=["store_id", "product_id"], how="left"
    )
    sku_summary["stock_source"] = sku_summary["current_stock"].notna().map(
        {True: "uploaded", False: "scenario"}
    )
    missing_stock = int(sku_summary["stock_source"].eq("scenario").sum())
    if inventory_file is not None and missing_stock:
        st.warning(f"{missing_stock} SKU(s) use scenario stock rather than uploaded stock.")
    sku_summary["current_stock"] = sku_summary["current_stock"].astype(float).fillna(fallback_stock)

    rows = []
    for row in sku_summary.itertuples(index=False):
        result = reorder_recommendation(
            average_daily_demand=float(row.forecast_lead_time_demand) / lead_time,
            lead_time_days=int(lead_time),
            current_stock=float(row.current_stock),
            safety_stock_days=float(safety_days),
            demand_std_dev=float(row.demand_std_dev or 0.0),
            service_level_z=float(service_level_z),
        )
        rows.append({
            "store_id": row.store_id,
            "product_id": row.product_id,
            "historical_avg_daily_demand": round(row.average_daily_demand, 2),
            "forecast_lead_time_demand": round(row.forecast_lead_time_demand, 2),
            "recent_demand_std": round(row.demand_std_dev or 0.0, 2),
            "current_stock": row.current_stock,
            "stock_source": row.stock_source,
            "days_of_cover": result["days_of_cover"],
            "reorder_point": result["reorder_point"],
            "suggested_order_qty": result["order_quantity"],
            "stockout_risk": result["stockout_risk"],
            "overstock_status": overstock_status(
                float(row.forecast_lead_time_demand) / lead_time,
                float(row.current_stock), max_cover_days,
            ),
            "reorder_required": result["reorder_required"],
        })
    recommendations = pd.DataFrame(rows).sort_values(
        ["reorder_required", "stockout_risk", "suggested_order_qty"],
        ascending=[False, True, False],
    )
    high_risk = int(recommendations["stockout_risk"].eq("High").sum())
    reorder_count = int(recommendations["reorder_required"].sum())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("SKUs to reorder", reorder_count)
    c2.metric("High stockout-risk SKUs", high_risk)
    c3.metric("Inventory source", stock_source)
    c4.metric("Excess / no-demand stock", int(recommendations["overstock_status"].ne("Normal").sum()))
    st.caption("Excess cover uses forecast lead-time average demand and the selected cover limit.")
    st.dataframe(recommendations, use_container_width=True, hide_index=True)
    st.download_button(
        "Download replenishment plan",
        data=recommendations.to_csv(index=False).encode("utf-8"),
        file_name="demandiq_replenishment_plan.csv",
        mime="text/csv",
    )
    st.caption(
        "If no inventory file is supplied, the fallback stock value is applied to every SKU. "
        "Missing SKUs in an uploaded inventory file also use that fallback. Confirm actual "
        "on-hand stock, purchase orders, pack sizes, supplier constraints, and expiry before ordering."
    )

with tab_method:
    st.subheader("One-step benchmark comparison")
    st.caption("Separate rolling one-step benchmark; not the multi-day dashboard evaluation.")
    if st.checkbox("Run optional one-step benchmark", value=False):
        with st.spinner("Evaluating forecasting strategies..."):
            benchmark_report, _, per_series_benchmark = cached_benchmark_report(
                sales, validation_days
            )
        benchmark_metrics = (
            pd.DataFrame(benchmark_report["metrics"])
            .rename_axis("method")
            .reset_index()
        )
        st.dataframe(benchmark_metrics, use_container_width=True, hide_index=True)
        st.caption(
            "Adaptive benchmark selection uses pre-validation demand patterns only; holdout errors "
            "never choose the method. Future forecasts apply the same policy using each SKU's "
            "full observed history."
        )
        st.subheader("Per-SKU demand pattern and selected method")
        st.dataframe(per_series_benchmark, use_container_width=True, hide_index=True)
        st.download_button(
            "Download per-SKU benchmark results",
            data=per_series_benchmark.to_csv(index=False).encode("utf-8"),
            file_name="demandiq_per_sku_benchmark.csv",
            mime="text/csv",
        )
        with st.expander("Benchmark interpretation"):
            st.markdown(build_benchmark_summary(benchmark_report))

    st.divider()
    st.subheader("How DemandIQ works")
    st.markdown(
        """
        1. **Validate:** check required fields, non-negative sales, duplicate records,
           and complete daily calendars for each store/SKU.
        2. **Engineer features:** calendar signals, 1/7/14/28-day lags, and shifted
           seven-day rolling statistics.
        3. **Evaluate:** compare Random Forest, last-day naive, seven-day seasonal naive,
           Croston SBA, and a transparent adaptive per-SKU policy on a chronological holdout.
        4. **Forecast:** select a per-SKU method from full history; recursively forecast
           Random Forest series, apply Croston SBA to intermittent/lumpy series, and
           keep no-demand series at zero.
        5. **Plan inventory:** calculate lead-time demand, a configurable safety
           buffer, a variability buffer, days of cover, and a suggested order quantity.
        """
    )
    st.subheader("Important assumptions")
    st.markdown(
        """
        - A missing daily row is not automatically treated as zero sales.
        - The demo dataset is synthetic; uploaded data should be checked before use.
        - WAPE can hide poor performance on individual SKUs; inspect SKU-level errors.
        - Inventory policy does not currently model purchase orders, supplier minimums,
          pack sizes, shelf life, promotions, lost sales, or capacity constraints.
        - The service-level multiplier is a planning parameter, not a calibrated guarantee.
        """
    )

st.divider()
st.caption(
    f"DemandIQ v{__version__} · Portfolio decision support, not purchase instructions."
)
