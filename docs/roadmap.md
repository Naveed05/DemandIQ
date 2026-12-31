# DemandIQ engineering roadmap

## Portfolio MVP release checklist

- [x] Package layout, installation instructions, and deterministic demo data
- [x] Input validation and leakage-aware lag/rolling feature engineering
- [x] Chronological forecast evaluation with MAE, RMSE, WAPE, last-day and seasonal-naive baselines
- [x] Croston SBA intermittent-demand benchmark with leakage-safe expanding-history predictions and unit tests
- [x] SKU demand-pattern segmentation (smooth, erratic, intermittent, lumpy, no demand) using training-history ADI and CV²
- [x] Transparent per-SKU adaptive benchmark policy selected from training-history demand patterns
- [x] Dashboard benchmark comparison with per-SKU selected methods, full adaptive metrics, CSV export, and cached results
- [x] Recursive multi-day forecasting
- [x] Adaptive future forecasts per SKU using full observed history (Random Forest, Croston SBA, and zero-demand policy)
- [x] Cache validation, adaptive future forecast, and benchmark computations for unchanged inputs and settings
- [x] SKU-level reorder point, safety buffer, stock cover, and stockout-risk recommendations
- [x] Streamlit dashboard with sales/inventory uploads, forecast comparisons, and CSV exports
- [x] Public UCI Online Retail adapter with provenance, license attribution, and documented transformation assumptions
- [x] Human-readable benchmark insights report with per-metric winners and baseline comparison
- [x] Unit tests, linting, and CI on Python 3.11 and 3.12
- [x] CI end-to-end smoke test that generates demo data and produces JSON, CSV, and Markdown benchmark reports
- [x] CI Docker image build
- [x] CI runtime smoke test that starts the container as its non-root user and probes the Streamlit health endpoint
- [x] Container deployment guide covering startup, health checks, operational boundaries, and hosted-platform handoff
- [x] Architecture, setup, data schemas, benchmark instructions, assumptions, and limitations documented

**MVP release status: complete.** CI verifies tests, lint, the synthetic-data benchmark workflow, Docker image construction, and a running-container HTTP health probe. The synthetic dataset is for reproducible functional validation only; it is not evidence of real-world forecasting accuracy.

## Expanded v1.0 acceptance checklist

- [x] 7/14/30/90-day future forecast selection and forecast-based lead-time replenishment
- [x] Fixed-origin horizon evaluation engine with series coverage
- [x] Verify dashboard horizon evaluation and insufficient-history behavior (Streamlit AppTest)
- [x] Implement and independently evaluate empirical uncertainty; report undercoverage without claiming calibration guarantees
- [x] CSV/Excel column mapping, templates, inventory alerts and exports
- [x] Reproduce real-data horizon benchmarks and document error and coverage
- [x] Verify end-to-end acceptance tests, Docker runtime and deployment path ([PR #18 CI](https://github.com/Naveed05/DemandIQ/actions/runs/52894874020))
- [x] Prepare [v1.0 release notes](release-notes-v1.md) and version metadata; final release requires successful main CI

The expanded portfolio v1.0 checklist is implemented; the final release is gated on green main CI. See [the measured horizon benchmark](../reports/uci_horizons/README.md) for high forecast error and undercoverage at 30/90 days; production accuracy is outside the release claim.

## Optional extensions — outside the MVP release scope

- [x] Run and publish a measured benchmark using the downloaded UCI Online Retail workbook. The committed report covers the top 100 eligible UK products and explicitly records the preprocessing and evaluation assumptions.
- [x] Re-run the UCI Online Retail benchmark with Croston SBA and publish the four-method comparison, aggregate metrics, and per-series error distributions.
- Capture dashboard screenshots from a locally running browser session for a richer portfolio presentation.
- Add database-backed persistence and schema migrations.
- Add FastAPI prediction endpoints.
- Add experiment tracking, model artifact versioning, drift detection, and data-quality monitoring.
- Extend inventory logic for purchase orders in transit, supplier minimum order quantities, pack sizes, expiry, storage capacity, promotions, lost sales, and supplier lead-time uncertainty.

## Demand segmentation milestone

The benchmark now classifies each product using ADI and CV² calculated strictly from pre-validation training history. It exports the pattern label and numeric statistics alongside each product's model metrics, enabling future per-pattern model analysis without leaking holdout information.

## Real-data benchmark milestone

The UCI Online Retail benchmark has been run on the selected top-100 product slice (35,082 daily rows, 100 series, 28-day chronological holdout). Croston SBA achieved the best aggregate MAE, RMSE, and WAPE among the four tested methods in this selected historical slice. See `reports/uci_online_retail/benchmark_summary.md` and `metrics.json`. This is a measured historical benchmark, not evidence of production readiness.

**Scope boundary:** DemandIQ is a complete, single-user, local portfolio MVP and decision-support demonstration. It is not represented as a production-validated retail replenishment platform. Any future extension should be scoped, implemented, tested, and documented before being described as complete.


## Adaptive forecasting policy milestone

The benchmark emits an adaptive per-SKU prediction and selected-method label. Smooth/erratic series use Random Forest; intermittent/lumpy series use Croston SBA; no-demand histories use a zero forecast. Benchmark selection uses only pre-validation training history and never chooses a method based on final holdout errors. The future-forecast path applies the same policy using each SKU's full observed history: Random Forest predictions are recursive, Croston SBA holds its final estimated rate across the requested horizon, and no-demand histories return zero. Empirical inner-validation model selection remains future work.


## Adaptive benchmark dashboard milestone

The Method & assumptions tab now displays Random Forest, naive, Croston SBA, and adaptive-selection metrics, alongside each SKU's training-history demand pattern and selected method. Per-SKU MAE, RMSE, and WAPE are exported for all methods, including adaptive selection. The dashboard caches validation predictions, adaptive future forecasts, and benchmark results for unchanged sales data and their respective validation/horizon settings.
