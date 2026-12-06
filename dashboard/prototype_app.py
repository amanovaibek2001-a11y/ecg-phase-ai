"""Technical prototype UI (TD-17): checks the Streamlit <-> engine link.

Run:  streamlit run dashboard\\prototype_app.py

TEST SIGNAL ONLY. This page shows a sine wave from a separate process; there is no ECG,
no model and no detection here. It will be replaced by the real dashboard in Phase 8.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from datetime import datetime, timezone

import plotly.graph_objects as go
import streamlit as st

from ecg_phase_ai.config import default_config_dir, load_config
from ecg_phase_ai.storage import CommandRepository, LiveStateRepository, open_database, resolve_database_path

PROJECT_ROOT = default_config_dir().parent
CONFIG = load_config()
DB_PATH = resolve_database_path(CONFIG.storage)
ENGINE_SCRIPT = PROJECT_ROOT / "scripts" / "prototype_engine.py"
REFRESH_S = CONFIG.ui.refresh_interval_ms / 1000.0
ENGINE_TIMEOUT_S = max(3.0, 4 * REFRESH_S)

st.set_page_config(page_title="ECG-PHASE AI - technical prototype", layout="wide")


def read_snapshot():
    """Open a short-lived connection (each Streamlit rerun may run in a different thread)."""
    conn = open_database(DB_PATH, CONFIG.storage)
    try:
        t0 = time.perf_counter()
        snap = LiveStateRepository(conn).read()
        read_ms = (time.perf_counter() - t0) * 1000.0
        recent = [
            dict(r)
            for r in conn.execute(
                "SELECT command_id AS id, command, status, error FROM commands ORDER BY command_id DESC LIMIT 5"
            )
        ]
    finally:
        conn.close()
    if snap is None:
        return None, None, read_ms, recent
    age_s = (datetime.now(timezone.utc) - datetime.fromisoformat(snap.updated_at)).total_seconds()
    return snap.state, age_s, read_ms, recent


def engine_online(state, age_s) -> bool:
    return state is not None and age_s is not None and age_s < ENGINE_TIMEOUT_S and not state.get("engine_exiting")


def send(command: str) -> None:
    conn = open_database(DB_PATH, CONFIG.storage)
    try:
        CommandRepository(conn).enqueue(command)
    finally:
        conn.close()


def launch_engine() -> None:
    kwargs = {}
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NEW_CONSOLE  # own window: survives closing Streamlit
    else:
        kwargs["start_new_session"] = True
    subprocess.Popen([sys.executable, str(ENGINE_SCRIPT)], cwd=str(PROJECT_ROOT), **kwargs)


st.title("Technical prototype: engine <-> UI link")
st.warning(
    "TECHNICAL PROTOTYPE (TD-17). The signal is a TEST SINE WAVE, not an ECG. "
    "No medical logic, no model, no detection. Research prototype, not a medical device."
)

@st.fragment(run_every=REFRESH_S)
def live_panel() -> None:
    state, age_s, read_ms, recent = read_snapshot()
    online = engine_online(state, age_s)

    # Controls live INSIDE the fragment, so they are enabled/disabled as the engine appears or dies.
    requested_at = st.session_state.get("launch_requested_at")
    launching = requested_at is not None and not online and time.time() - requested_at < 15
    c1, c2, c3, c4 = st.columns(4)
    if c1.button("Launch engine process", disabled=online or launching, key="btn_launch"):
        launch_engine()
        st.session_state["launch_requested_at"] = time.time()
        launching = True
    if c2.button("START", disabled=not online, key="btn_start"):
        send("START")
    if c3.button("STOP", disabled=not online, key="btn_stop"):
        send("STOP")
    if c4.button("RESET_SESSION", disabled=not online, key="btn_reset"):
        send("RESET_SESSION")
    if launching:
        st.info("Engine is starting in a separate console window...")
    elif not online:
        st.caption("Engine is offline: the command buttons are disabled until it publishes a fresh snapshot.")

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Engine", "ONLINE" if online else "OFFLINE")
    m2.metric("Lifecycle", state["lifecycle"] if online else "unavailable")
    m3.metric("Samples generated", f"{state['samples_generated']}" if online else "unavailable")
    m4.metric("Snapshot age, ms", f"{age_s * 1000:.0f}" if age_s is not None else "unavailable")
    m5.metric("Snapshot #", f"{state['snapshot_seq']}" if state else "unavailable")
    m6.metric("DB read, ms", f"{read_ms:.1f}")

    fig = go.Figure()
    if state and state.get("waveform"):
        dt = state["waveform_dt_s"]
        fig.add_trace(go.Scatter(x=[i * dt for i in range(len(state["waveform"]))], y=state["waveform"], mode="lines"))
    fig.update_layout(
        height=320,
        margin=dict(l=10, r=10, t=30, b=10),
        title=state["signal_kind"] if state else "no data yet",
        xaxis_title="s (within the last window)",
        yaxis_title="test signal",
        uirevision="prototype",
    )
    st.plotly_chart(fig, width="stretch", key="prototype_wave")

    st.caption("Last commands")
    st.table(recent if recent else [{"id": "-", "command": "-", "status": "-", "error": "-"}])


live_panel()

st.divider()
st.markdown(
    "**Manual checks:** (1) start the engine and press START; (2) close this browser tab and stop Streamlit "
    "(Ctrl+C) - the engine window must keep counting; (3) start Streamlit again - the counter must continue."
)
