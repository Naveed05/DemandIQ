# DemandIQ v1.0.0 release notes

## What changed since the original portfolio MVP

- 7/14/30/90-day adaptive future forecasts, fixed-origin backtesting and coverage.
- Forecast-driven supplier lead-time replenishment, overstock and stockout alerts,
  stock provenance and downloadable forecasts, evaluation, and recommendations.
- CSV/XLSX column mapping, usable sales and inventory templates.
- Batched recursive inference, optional independently evaluated daily empirical
  intervals, explicit insufficient-history handling and undercoverage warnings.
- Streamlit acceptance tests, upload-to-forecast-to-inventory regression tests,
  and a measured real-data multi-horizon benchmark.
- Local Docker Compose binds to loopback by default; the Docker runtime health
  check runs in CI.

## Release gate

The functional release candidate passed Python 3.11/3.12 tests, Ruff,
the synthetic benchmark, Docker build, and runtime health in
[PR #18 CI](https://github.com/Naveed05/DemandIQ/actions/runs/52894874020).
Version finalization requires the same checks to pass on the release PR and
final main commit. The local and Docker quickstart paths
are in the [README](../README.md) and [deployment guide](deployment.md).

## Known limitations

The [real-data horizon benchmark](../reports/uci_horizons/README.md) reports high
WAPE, incomplete series coverage, and substantial undercoverage for the 30- and
90-day intervals. This is a single-user, local decision-support portfolio app;
it is not production-validated and does not provide authentication or durable
multi-user storage. No public deployment is claimed.
