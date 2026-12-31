"""Measure fixed-origin multi-day forecasting on a supplied daily sales CSV."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from demandiq.backtesting import backtest_horizon
from demandiq.data import validate_sales_frame
from demandiq.uncertainty import calibrate_intervals


def _finite(value):
    return float(value) if np.isfinite(value) else None


def run_horizon_benchmarks(
    frame: pd.DataFrame, output: Path, horizons: tuple[int, ...] = (7, 14, 30, 90)
) -> list[dict]:
    """Export predictions, metrics and independent empirical interval diagnostics."""
    data = validate_sales_frame(frame)
    output.mkdir(parents=True, exist_ok=True)
    results = []
    for days in horizons:
        try:
            scored, metrics = backtest_horizon(data, days)
        except ValueError as exc:
            results.append({"horizon_days": days, "error": str(exc)})
            continue
        scored.to_csv(output / f"predictions_{days}d.csv", index=False)
        row = {key: _finite(value) for key, value in metrics.items()}
        row["origin"] = str(scored["origin"].iloc[0].date())
        row["predictions"] = len(scored)
        try:
            radii, interval_metrics = calibrate_intervals(data, days)
            radii.to_csv(output / f"interval_validation_{days}d.csv", index=False)
            row["intervals"] = {key: _finite(value) for key, value in interval_metrics.items()}
        except ValueError as exc:
            row["intervals"] = {"error": str(exc)}
        results.append(row)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    data = pd.read_csv(args.input, dtype={"store_id": str, "product_id": str})
    results = run_horizon_benchmarks(data, args.output_dir)
    report = {
        "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "daily_rows": len(data),
        "series": int(data.groupby(["store_id", "product_id"]).ngroups),
        "evaluation": "fixed-origin recursive adaptive forecast; complete holdout series only",
        "interval_evaluation": "two earlier blocks for calibration; final block for coverage",
        "horizons": results,
    }
    (args.output_dir / "horizon_metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, allow_nan=False))
    if any("error" in row for row in results):
        raise SystemExit("One or more point-forecast horizons could not be scored.")


if __name__ == "__main__":
    main()
