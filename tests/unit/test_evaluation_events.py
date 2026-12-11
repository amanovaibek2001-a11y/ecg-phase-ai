"""Event-level evaluation (Phase 6, step 6.2): every number is worked out by hand in the comments."""

from __future__ import annotations

import numpy as np
import pytest

from ecg_phase_ai.config import ConfigError, EvaluationConfig, load_config
from ecg_phase_ai.evaluation import (
    EvaluationError,
    RecordEvents,
    bootstrap_event_summary,
    evaluate_record_events,
    events_from_cycles,
    pool_events,
    raise_alarms,
)

CFG = EvaluationConfig()  # gap 2, before 1 s, after 2 s, k 2 of 3, hysteresis 3


def _record(n=60, path=(), suspicious=(), artifact=(), name="r"):
    """Cycles one second apart: R at i s, known at i + 0.6 s; score 1.0 for suspicious cycles, else 0.1; threshold 0.5."""
    i = np.arange(n, dtype=float)
    label = np.zeros(n, dtype=int)
    label[list(path)] = 1
    label[list(artifact)] = 2
    score = np.full(n, 0.1)
    score[list(suspicious)] = 1.0
    return dict(record=name, label=label, r_s=i, rr_next_s=np.ones(n), known_s=i + 0.6, scores=score, threshold=0.5, config=CFG)


def test_events_merge_runs_separated_by_at_most_the_gap():
    label = [0, 1, 1, 0, 0, 1, 0, 0, 0, 1]
    ev = events_from_cycles(label, np.arange(10.0), merge_gap_cycles=2)
    # runs at 1-2, 5 and 9; between 2 and 5 two normal cycles (merged), between 5 and 9 three (not merged)
    assert [(e.start_s, e.end_s, e.n_cycles) for e in ev] == [(1.0, 5.0, 3), (9.0, 9.0, 1)]
    ev0 = events_from_cycles(label, np.arange(10.0), merge_gap_cycles=0)
    assert [(e.start_s, e.end_s) for e in ev0] == [(1.0, 2.0), (5.0, 5.0), (9.0, 9.0)]
    assert events_from_cycles([0, 0, 0], np.arange(3.0), 2) == []


def test_alarm_needs_k_of_m_and_waits_for_hysteresis():
    flags = [0, 1, 0, 1, 1, 0, 0, 0, 0, 1, 1]
    r = np.arange(11.0)
    al = raise_alarms(flags, r + 0.6, r, k=2, m=3, hysteresis_cycles=3)
    # i=3: last three [1,0,1] -> alarm, earliest suspicious cycle 1. Disarmed; normal cycles 5,6,7 re-arm at 7.
    # i=9: [0,0,1] one only; i=10: [0,1,1] -> alarm at 10, earliest suspicious 9
    assert [(a.time_s, a.onset_s) for a in al] == [(3.6, 1.0), (10.6, 9.0)]


def test_k1_m1_hysteresis_1():
    r = np.arange(4.0)
    al = raise_alarms([1, 1, 0, 1], r, r, k=1, m=1, hysteresis_cycles=1)
    assert [a.time_s for a in al] == [0.0, 3.0]  # cycle 1 is suspicious but disarmed; cycle 2 is normal and re-arms


def test_alarm_arguments_are_checked():
    r = np.arange(3.0)
    with pytest.raises(EvaluationError):
        raise_alarms([0, 1, 1], r, r, k=3, m=2, hysteresis_cycles=3)
    with pytest.raises(EvaluationError):
        raise_alarms([0, 1], r, r, k=1, m=1, hysteresis_cycles=1)


def test_found_event_false_alarm_latency_and_normal_time():
    # event: pathology cycles 20-24 (start 20 s, end 24 s), zone [19, 26]. Suspicious 21, 22 -> alarm at cycle 22, known 22.6 s.
    # Suspicious 40, 41 -> alarm at cycle 41, outside the zone: a false alarm.
    res = evaluate_record_events(**_record(path=range(20, 25), suspicious=[21, 22, 40, 41]))
    assert (res.n_events, res.n_detected, res.false_alarms, res.repeat_alarms) == (1, 1, 1, 0)
    assert res.latencies_s == [pytest.approx(2.6)]  # 22.6 - 20
    assert res.start_errors_s == [pytest.approx(1.0)]  # earliest suspicious cycle 21 - 20
    # normal time: 60 cycles of 1 s, 8 of them (R from 19 to 26) inside the zone -> 52 s
    assert res.normal_s == pytest.approx(52.0)
    assert res.false_alarms_per_hour == pytest.approx(3600 / 52)
    assert res.sensitivity == 1.0


def test_missed_event():
    res = evaluate_record_events(**_record(path=range(20, 25)))
    assert (res.n_events, res.n_detected, res.false_alarms) == (1, 0, 0)
    assert res.sensitivity == 0.0 and res.latencies_s == []


def test_second_alarm_of_the_same_event_is_a_repeat_not_a_false_alarm():
    # long event 20-30. Suspicious 20, 21 -> alarm at 21. Cycles 22-24 are missed (quiet 3 re-arms at 24). Suspicious 25, 26 -> alarm at 26. Both in the zone [19, 32]
    res = evaluate_record_events(**_record(path=range(20, 31), suspicious=[20, 21, 25, 26]))
    assert (res.n_detected, res.repeat_alarms, res.false_alarms) == (1, 1, 0)
    assert res.latencies_s == [pytest.approx(1.6)]  # first alarm only: 21.6 - 20


def test_alarm_just_before_the_event_counts_inside_the_tolerance_and_earlier_does_not():
    # event starts at 20; zone starts at 19. Alarm at cycle 19 (known 19.6) is inside: detected with negative latency.
    inside = evaluate_record_events(**_record(path=range(20, 25), suspicious=[18, 19]))
    assert inside.n_detected == 1 and inside.false_alarms == 0 and inside.latencies_s == [pytest.approx(-0.4)]
    # alarm at cycle 16 (known 16.6) is before 19: a false alarm, and the event is missed
    early = evaluate_record_events(**_record(path=range(20, 25), suspicious=[15, 16]))
    assert early.n_detected == 0 and early.false_alarms == 1


def test_artifact_cycles_are_dropped():
    res = evaluate_record_events(**_record(path=range(20, 25), suspicious=[21, 22], artifact=range(0, 5)))
    assert res.n_cycles == 55 and res.normal_s == pytest.approx(47.0)  # the five artifact cycles are in neither the events nor the normal time


def test_continuous_pathology_record_is_reported_apart():
    res = evaluate_record_events(**_record(path=range(10, 50), suspicious=range(10, 50)))  # 40 of 60 cycles: 0.67 > 0.5
    assert res.continuous and res.n_events == 0 and res.false_alarms == 0
    assert np.isnan(res.sensitivity)


def test_a_record_without_evaluated_cycles_or_with_bad_scores_is_refused():
    with pytest.raises(EvaluationError):
        evaluate_record_events(**_record(n=3, artifact=range(3)))
    bad = _record()
    bad["scores"][3] = np.nan
    with pytest.raises(EvaluationError):
        evaluate_record_events(**bad)
    short = _record()
    short["scores"] = short["scores"][:-1]
    with pytest.raises(EvaluationError):
        evaluate_record_events(**short)


def _result(name, events, detected, fa, normal_s, lat=(), continuous=False):
    return RecordEvents(name, 100, 10, continuous, events, detected, fa, 0, normal_s, list(lat), list(lat))


def test_pooling_sums_records_and_leaves_continuous_ones_out():
    rs = [_result("a", 2, 1, 3, 1800.0, [1.0]), _result("b", 4, 4, 1, 5400.0, [3.0, 2.0, 2.5, 1.5]), _result("c", 9, 0, 99, 100.0, continuous=True)]
    p = pool_events(rs)
    assert p["n_events"] == 6 and p["n_detected"] == 5 and p["sensitivity"] == pytest.approx(5 / 6)
    assert p["false_alarms"] == 4 and p["normal_hours"] == pytest.approx(2.0) and p["false_alarms_per_hour"] == pytest.approx(2.0)
    assert p["continuous_records"] == ["c"] and p["latency_median_s"] == pytest.approx(2.0)


def test_bootstrap_summary_is_deterministic_and_contains_the_estimate():
    rs = [_result(f"r{i}", 3, 2 + (i % 2), i % 3, 1800.0 + 100 * i, [1.0 + 0.1 * i]) for i in range(8)]
    cfg = EvaluationConfig(bootstrap_n=300)
    a, b = bootstrap_event_summary(rs, cfg), bootstrap_event_summary(rs, cfg)
    assert a["sensitivity_ci"] == b["sensitivity_ci"]
    lo, hi = a["sensitivity_ci"]
    assert lo <= a["estimate"]["sensitivity"] <= hi
    flo, fhi = a["false_alarms_per_hour_ci"]
    assert flo <= a["estimate"]["false_alarms_per_hour"] <= fhi


def test_bootstrap_summary_needs_two_usable_records():
    with pytest.raises(EvaluationError):
        bootstrap_event_summary([_result("a", 1, 1, 0, 100.0), _result("b", 1, 1, 0, 100.0, continuous=True)], CFG)


def test_bootstrap_summary_refuses_when_there_are_no_events():
    rs = [_result(f"z{i}", 0, 0, 0, 100.0) for i in range(5)]
    with pytest.raises(EvaluationError, match="not reliable"):
        bootstrap_event_summary(rs, EvaluationConfig(bootstrap_n=100))


def test_evaluation_config_is_loaded_and_validated():
    assert load_config().evaluation == CFG
    assert load_config(overrides={"evaluation": {"confirm_k": 1, "confirm_m": 1}}).evaluation.confirm_k == 1
    for bad in ({"confirm_k": 4, "confirm_m": 3}, {"tolerance_before_s": -1.0}, {"hysteresis_cycles": 0}, {"continuous_share": 0.0}, {"nope": 1}):
        with pytest.raises(ConfigError):
            load_config(overrides={"evaluation": bad})
