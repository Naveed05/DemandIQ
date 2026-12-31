from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"


def test_demo_dashboard_runs_and_changes_horizon():
    app = AppTest.from_file(str(APP), default_timeout=120).run()
    assert not app.exception
    assert any(metric.label == "Adaptive WAPE" for metric in app.metric)
    assert any(metric.label == "SKUs to reorder" for metric in app.metric)
    horizon = next(widget for widget in app.selectbox if widget.label == "Forecast horizon (days)")
    for value in (7, 30, 90):
        horizon.set_value(value).run()
        assert not app.exception
        assert any(f"next {value} days" in header.value for header in app.subheader)
        horizon = next(widget for widget in app.selectbox if widget.label == "Forecast horizon (days)")


def test_dashboard_handles_insufficient_history():
    app = AppTest.from_file(str(APP), default_timeout=120).run()
    next(widget for widget in app.slider if widget.label == "Demo history (days)").set_value(90)
    next(widget for widget in app.selectbox if widget.label == "Forecast horizon (days)").set_value(90)
    next(widget for widget in app.checkbox if widget.label == "Estimate daily forecast uncertainty").set_value(True)
    app.run()
    assert not app.exception
    assert any("Horizon evaluation unavailable" in warning.value for warning in app.warning)
    assert any("Forecast uncertainty unavailable" in warning.value for warning in app.warning)
    assert any(metric.label == "SKUs to reorder" for metric in app.metric)
