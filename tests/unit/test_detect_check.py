"""Step 7.3: the glue of scripts/detect_check.py (events from streamed scores) on synthetic data, no MIT-BIH files needed."""

import importlib.util
from pathlib import Path

import numpy as np

from ecg_phase_ai.config import load_config
from ecg_phase_ai.evaluation.events import evaluate_record_events
from ecg_phase_ai.evaluation.experiments import ScoredRecord

spec = importlib.util.spec_from_file_location("detect_check", Path(__file__).resolve().parents[2] / "scripts" / "detect_check.py")
dc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dc)

FS = 360.0


def record(n=300, seed=0):
    rng = np.random.default_rng(seed)
    label = np.zeros(n, dtype=int)
    label[100:106] = 1
    label[220:224] = 1
    score = np.where(label == 1, rng.uniform(1.5, 3.0, n), rng.uniform(0.1, 0.8, n))
    r = 1000 + np.arange(n) * 300
    known = r + 150
    sr = ScoredRecord("t", np.arange(n), score, label, (label == 0).astype(int), r / FS, np.full(n, 300 / FS), known / FS)
    stream = {i: (i, int(r[i]), float(score[i]), True, int(known[i])) for i in range(n)}
    return sr, stream


def test_streamed_events_equal_offline_when_scores_and_times_agree():
    config = load_config()
    sr, by_index = record()
    a = evaluate_record_events("t", sr.label, sr.r_s, sr.rr_next_s, sr.known_s, sr.scores, 1.0, config.evaluation)
    b = dc.evaluate(config, "t", sr, by_index, 1.0, FS)
    assert (a.n_events, a.n_detected, a.false_alarms, a.latencies_s) == (b.n_events, b.n_detected, b.false_alarms, b.latencies_s) and a.n_events == 2 and a.n_detected == 2


def test_cycles_inside_the_calibration_are_not_judged():
    config = load_config()
    sr, by_index = record()
    inside = dc.evaluate(config, "t", sr, by_index, 1.0, FS, skip_until_sample=by_index[110][4])  # the first event lies in the calibration
    assert inside.n_events == 2 and inside.n_detected == 1
    never = dc.evaluate(config, "t", sr, by_index, 1.0, FS, skip_until_sample=float("inf"))
    assert never.n_detected == 0 and never.false_alarms == 0


def test_the_detector_wrapper_accepts_the_plain_tuples():
    from ecg_phase_ai.detection import DetectorParams
    sr, by_index = record()
    d = dc.run(DetectorParams.from_config(load_config(), 1.0), list(by_index.values()))
    assert len(d.alarms) == 2 and d.n_judged == 300
