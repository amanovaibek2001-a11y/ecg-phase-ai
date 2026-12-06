"""The prototype page must render without errors when the engine is offline."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[2] / "dashboard" / "prototype_app.py"


def test_page_renders_with_engine_offline(tmp_path, monkeypatch):
    monkeypatch.setenv("ECG_PHASE_AI_DB", str(tmp_path / "ui.db"))
    at = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not at.exception
    labels = {m.label: m.value for m in at.metric}
    assert labels["Engine"] == "OFFLINE"
    assert labels["Lifecycle"] == "unavailable"
    assert labels["Samples generated"] == "unavailable"  # no invented values (SRS 29.3)
    assert all(b.disabled for b in at.button if b.label in {"START", "STOP", "RESET_SESSION"})
