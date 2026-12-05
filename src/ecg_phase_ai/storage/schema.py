"""SQLite schema (docs/ARCHITECTURE.md, section 9.1).

Times are stored as ISO-8601 UTC text. Optional / not yet measured values are NULL,
never placeholders (SRS 29.3). The DDL is idempotent (CREATE ... IF NOT EXISTS).
"""

SCHEMA_VERSION = 1

DDL = """
CREATE TABLE IF NOT EXISTS monitoring_sessions (
    session_id     TEXT PRIMARY KEY,
    start_time     TEXT NOT NULL,
    end_time       TEXT,
    source_type    TEXT NOT NULL,
    source_ref     TEXT,
    model_id       TEXT,
    config_snapshot TEXT,
    anomaly_count  INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS anomaly_events (
    event_id            TEXT PRIMARY KEY,
    session_id          TEXT NOT NULL REFERENCES monitoring_sessions(session_id),
    start_time          TEXT NOT NULL,
    end_time            TEXT,
    predicted_category  TEXT,
    anomaly_score       REAL,
    threshold           REAL,
    signal_quality      REAL,
    processing_time_ms  REAL,
    segment_ref         TEXT,
    is_injected         INTEGER NOT NULL DEFAULT 0 CHECK (is_injected IN (0, 1))
);
CREATE INDEX IF NOT EXISTS idx_events_session_time ON anomaly_events(session_id, start_time);

CREATE TABLE IF NOT EXISTS training_runs (
    run_id        TEXT PRIMARY KEY,
    architecture  TEXT NOT NULL,
    dataset_id    TEXT,
    params_json   TEXT,
    seed          INTEGER,
    start_time    TEXT,
    duration_s    REAL,
    status        TEXT NOT NULL CHECK (status IN ('queued', 'running', 'completed', 'failed', 'stopped')),
    best_epoch    INTEGER,
    history_ref   TEXT
);

CREATE TABLE IF NOT EXISTS models (
    model_id          TEXT PRIMARY KEY,
    path              TEXT NOT NULL,
    architecture      TEXT,
    input_spec_json   TEXT,
    created_at        TEXT,
    dataset_id        TEXT,
    thresholds_json   TEXT,
    versions_json     TEXT
);

CREATE TABLE IF NOT EXISTS evaluation_results (
    eval_id       TEXT PRIMARY KEY,
    model_id      TEXT,
    run_id        TEXT,
    dataset_id    TEXT,
    split         TEXT,
    experiment    TEXT,
    metric_name   TEXT NOT NULL,
    value         REAL,
    details_json  TEXT,
    created_at    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_eval_experiment ON evaluation_results(experiment, metric_name);

CREATE TABLE IF NOT EXISTS performance_measurements (
    measurement_id  INTEGER PRIMARY KEY AUTOINCREMENT,
    stage           TEXT NOT NULL,
    value_ms        REAL NOT NULL,
    conditions_json TEXT,
    created_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS commands (
    command_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at    TEXT NOT NULL,
    command       TEXT NOT NULL,
    payload_json  TEXT NOT NULL DEFAULT '{}',
    status        TEXT NOT NULL DEFAULT 'pending'
                  CHECK (status IN ('pending', 'processing', 'done', 'failed')),
    finished_at   TEXT,
    error         TEXT
);
CREATE INDEX IF NOT EXISTS idx_commands_status ON commands(status, command_id);

CREATE TABLE IF NOT EXISTS live_state (
    id          INTEGER PRIMARY KEY CHECK (id = 1),
    updated_at  TEXT NOT NULL,
    state_json  TEXT NOT NULL
);
"""
