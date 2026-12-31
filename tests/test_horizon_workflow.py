import pandas as pd

from demandiq.uncertainty import calibrate_intervals
from scripts.benchmark_horizons import run_horizon_benchmarks


def test_horizon_exports_and_insufficient_interval_history(tmp_path):
    frame = pd.DataFrame({
        "date": pd.date_range("2025-01-01", periods=130),
        "store_id": "01",
        "product_id": "001",
        "sales": [10 if i % 10 == 0 else 0 for i in range(130)],
    })
    results = run_horizon_benchmarks(frame, tmp_path)
    assert [row["horizon_days"] for row in results] == [7, 14, 30, 90]
    for row in results:
        days = int(row["horizon_days"])
        assert row["predictions"] == days
        exported = pd.read_csv(tmp_path / f"predictions_{days}d.csv", dtype={"product_id": str})
        assert len(exported) == days
        assert exported["product_id"].eq("001").all()
    assert "observed_coverage" in results[0]["intervals"]
    assert "error" in results[-1]["intervals"]
    assert calibrate_intervals(frame, 7)[1]["validation_points"] == 7
