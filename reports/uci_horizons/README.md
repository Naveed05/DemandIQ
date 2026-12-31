# UCI Online Retail — fixed-origin horizon benchmark

Measured on 31 December 2026 using the UCI Machine Learning Repository
[Online Retail dataset](https://archive.ics.uci.edu/dataset/352/online+retail)
(CC BY 4.0; Daqing Chen, 2015, DOI 10.24432/C5BW33).
The 35,082 prepared daily observations span December 2010–December 2011
and represent 100 UK products. The country is a location proxy, not a store.
The workbook and prepared CSV SHA-256 digests, dependency versions, full
precision metrics and cutoffs are recorded in [horizon_metrics.json](horizon_metrics.json).

## Measured results

Point predictions use the adaptive Random Forest / Croston SBA / zero policy;
each horizon is predicted recursively from its own cutoff, with no holdout
sales used in training or recursive features. Only complete holdouts are
evaluated; the coverage column makes exclusions explicit.

| Horizon | Predictions | Series coverage | MAE (units) | RMSE (units) | WAPE |
|---|---:|---:|---:|---:|---:|
| 7 days | 567 | 81/100 | 70.61 | 158.73 | 110.15% |
| 14 days | 1,134 | 81/100 | 70.34 | 135.85 | 105.98% |
| 30 days | 2,430 | 81/100 | 117.41 | 204.08 | 173.03% |
| 90 days | 7,290 | 81/100 | 56.98 | 136.04 | 100.02% |

Empirical per-series daily intervals use absolute residuals from two earlier,
disjoint horizon-matched holdouts, then measure coverage on the final holdout.
The nominal interval level is 90%.

| Horizon | Interval-checked series | Test points | Observed coverage | Mean width (units) |
|---|---:|---:|---:|---:|
| 7 days | 81 | 567 | 92.77% | 295.16 |
| 14 days | 81 | 1,134 | 93.56% | 306.54 |
| 30 days | 81 | 2,430 | 73.17% | 202.96 |
| 90 days | 67 | 6,030 | 75.92% | 1,151.87 |

## Interpretation and limitations

- WAPE is approximately 100% or higher for all four horizons, so point forecasts
  have substantial error. The 30-day error is especially high; different
  horizons use different date ranges and are not rank-comparable experiments.
- 30- and 90-day intervals miss the nominal coverage target and 90-day bounds
  are very wide. Even the shorter horizons have wide intervals. The dashboard
  warns when observed coverage is below nominal; the intervals are diagnostics,
  not guaranteed probabilistic forecasts, cumulative-demand bounds, or service levels.
- The top-100 sample is selected using total observed volume, and complete final
  holdouts exclude products whose observed series ended earlier. This is a
  retrospective, potentially biased sample—not a prospective retailer cohort.
  Training and calibration do not use final holdout sales, but the cohort
  selection is not prospective. Zero-filled missing transaction days are an
  assumption; stock availability and lost sales are not known.
- These fixed-origin metrics are not comparable to the historical rolling
  one-step benchmark. No model or interval hyperparameter was tuned on this
  final test. Independent retail datasets and additional rolling origins are
  needed before production use.

## Reproduce

Download the official UCI workbook and run from the repository root:

```bash
python scripts/prepare_uci_online_retail.py --input "Online Retail.xlsx" --output data/processed/uci_online_retail_daily.csv
python scripts/benchmark_horizons.py --input data/processed/uci_online_retail_daily.csv --output-dir reports/local_horizons
```

The benchmark emits per-horizon prediction CSVs, interval validation CSVs, and
a JSON report. The raw workbook is not committed; these aggregate metrics are.
