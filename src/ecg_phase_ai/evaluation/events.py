"""Event-level evaluation (Phase 6, step 6.2, TD-46; METHODOLOGY section 12, SRS 14.4).

From cycles to events and alarms, all on arrays of one record sorted in time:
* an EVENT is a run of pathology cycles; runs separated by at most `merge_gap_cycles` normal cycles are one event (artifact and unlabelled cycles
  are left out of the sequence, as in the cycle metrics);
* a cycle is SUSPICIOUS when its score is at or above the threshold; an ALARM needs `confirm_k` suspicious cycles among the last `confirm_m`
  and then waits for `hysteresis_cycles` normal cycles in a row before the next one;
* the alarm time is the moment the cycle is KNOWN (`complete_at`: after the next R and the detector delay), so latency is not the 50 ms of inference;
* an alarm is matched to an event if it falls in [start - before, end + after] (the effect of an event reaches outside its label, R-30). The first
  alarm of an event gives the detection latency; further alarms of the same event are "repeat alarms", not false ones; the rest are FALSE alarms;
* false alarms per hour use the normal time outside every tolerance zone;
* a record where pathology is most of the cycles is "continuous pathology" (R-34): its events are not counted and it is reported apart.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ecg_phase_ai.config import EvaluationConfig
from ecg_phase_ai.evaluation.metrics import EvaluationError

LABEL_NORMAL, LABEL_PATHOLOGY = 0, 1  # the same codes as features.cycle_sets


@dataclass(frozen=True)
class Event:
    start_s: float  # time of R of the first pathology cycle
    end_s: float  # time of R of the last pathology cycle
    n_cycles: int


@dataclass(frozen=True)
class Alarm:
    time_s: float  # when the alarm is raised (the cycle is known)
    onset_s: float  # time of R of the earliest suspicious cycle among the last m


def events_from_cycles(label, r_s, merge_gap_cycles: int) -> list[Event]:
    """Events of a record; `label` and `r_s` are those of the EVALUATED cycles (normal and pathology only), in time order."""
    y = np.asarray(label) == LABEL_PATHOLOGY
    r = np.asarray(r_s, dtype=np.float64)
    if len(y) != len(r):
        raise EvaluationError("labels and times differ in length")
    idx = np.flatnonzero(y)
    if len(idx) == 0:
        return []
    events, first, last = [], int(idx[0]), int(idx[0])
    for i in idx[1:]:
        if int(i) - last - 1 <= merge_gap_cycles:  # the cycles between are normal (all evaluated cycles are normal or pathology)
            last = int(i)
        else:
            events.append(Event(float(r[first]), float(r[last]), int(y[first : last + 1].sum())))
            first = last = int(i)
    events.append(Event(float(r[first]), float(r[last]), int(y[first : last + 1].sum())))
    return events


def raise_alarms(suspicious, known_s, r_s, k: int, m: int, hysteresis_cycles: int) -> list[Alarm]:
    """Alarms from the suspicious cycles (see the module text). All arrays are of the evaluated cycles of one record, in time order."""
    f = np.asarray(suspicious, dtype=bool)
    known, r = np.asarray(known_s, dtype=np.float64), np.asarray(r_s, dtype=np.float64)
    if not (len(f) == len(known) == len(r)):
        raise EvaluationError("suspicious flags and times differ in length")
    if not (1 <= k <= m) or hysteresis_cycles < 1:
        raise EvaluationError("need 1 <= k <= m and hysteresis_cycles >= 1")
    alarms, armed, quiet = [], True, 0
    for i in range(len(f)):
        quiet = 0 if f[i] else quiet + 1
        if not armed:
            if quiet >= hysteresis_cycles:
                armed = True
            continue
        window = f[max(0, i - m + 1) : i + 1]
        if window.sum() >= k:
            onset = i - len(window) + 1 + int(np.flatnonzero(window)[0])
            alarms.append(Alarm(float(known[i]), float(r[onset])))
            armed, quiet = False, 0
    return alarms


@dataclass
class RecordEvents:
    record: str
    n_cycles: int
    n_pathology: int
    continuous: bool  # most cycles are pathology: no event counts (R-34)
    n_events: int = 0
    n_detected: int = 0
    false_alarms: int = 0
    repeat_alarms: int = 0
    normal_s: float = 0.0  # normal time outside every tolerance zone
    latencies_s: list[float] = field(default_factory=list)  # first alarm time - event start, per detected event
    start_errors_s: list[float] = field(default_factory=list)  # onset of the first alarm - event start

    @property
    def sensitivity(self) -> float:
        return self.n_detected / self.n_events if self.n_events else float("nan")

    @property
    def false_alarms_per_hour(self) -> float:
        return self.false_alarms / (self.normal_s / 3600.0) if self.normal_s > 0 else float("nan")


def evaluate_record_events(record, label, r_s, rr_next_s, known_s, scores, threshold: float, config: EvaluationConfig) -> RecordEvents:
    """Event-level result of one record. Cycles with label other than normal or pathology (artifact, unlabelled) are dropped first.
    `rr_next_s` is the length of each cycle in seconds (R to the next R): the sum over normal cycles outside the zones is the normal time."""
    lab, r = np.asarray(label), np.asarray(r_s, dtype=np.float64)
    n = len(lab)
    arrays = {"r_s": r, "rr_next_s": np.asarray(rr_next_s, dtype=np.float64), "known_s": np.asarray(known_s, dtype=np.float64), "scores": np.asarray(scores, dtype=np.float64)}
    if any(len(a) != n for a in arrays.values()):
        raise EvaluationError("the arrays of a record differ in length")
    keep = (lab == LABEL_NORMAL) | (lab == LABEL_PATHOLOGY)
    lab, r, rr, known, sc = lab[keep], r[keep], arrays["rr_next_s"][keep], arrays["known_s"][keep], arrays["scores"][keep]
    if len(lab) == 0:
        raise EvaluationError(f"record {record}: no evaluated cycles")
    if not np.isfinite(sc).all():
        raise EvaluationError(f"record {record}: scores must be finite numbers")
    path = lab == LABEL_PATHOLOGY
    out = RecordEvents(str(record), len(lab), int(path.sum()), bool(path.mean() > config.continuous_share))
    if out.continuous:
        return out
    events = events_from_cycles(lab, r, config.merge_gap_cycles)
    alarms = raise_alarms(sc >= threshold, known, r, config.confirm_k, config.confirm_m, config.hysteresis_cycles)
    zones = [(e.start_s - config.tolerance_before_s, e.end_s + config.tolerance_after_s) for e in events]
    out.n_events = len(events)
    first_alarm: dict[int, Alarm] = {}
    for a in alarms:
        hit = next((j for j, (lo, hi) in enumerate(zones) if lo <= a.time_s <= hi), None)
        if hit is None:
            out.false_alarms += 1
        elif hit in first_alarm:
            out.repeat_alarms += 1
        else:
            first_alarm[hit] = a
    out.n_detected = len(first_alarm)
    for j, a in sorted(first_alarm.items()):
        out.latencies_s.append(a.time_s - events[j].start_s)
        out.start_errors_s.append(a.onset_s - events[j].start_s)
    in_zone = np.zeros(len(r), dtype=bool)
    for lo, hi in zones:
        in_zone |= (r >= lo) & (r <= hi)
    out.normal_s = float(rr[~path & ~in_zone].sum())
    return out


def pool_events(results: list[RecordEvents]) -> dict:
    """Totals over records. Continuous-pathology records are listed but do not enter the sums."""
    used = [x for x in results if not x.continuous]
    ev, det = sum(x.n_events for x in used), sum(x.n_detected for x in used)
    fa, hours = sum(x.false_alarms for x in used), sum(x.normal_s for x in used) / 3600.0
    lat = np.array([v for x in used for v in x.latencies_s], dtype=np.float64)
    err = np.array([v for x in used for v in x.start_errors_s], dtype=np.float64)
    q = lambda a, p: float(np.percentile(a, p)) if len(a) else float("nan")  # noqa: E731
    return {
        "n_records": len(used), "continuous_records": [x.record for x in results if x.continuous],
        "n_events": ev, "n_detected": det, "sensitivity": det / ev if ev else float("nan"),
        "false_alarms": fa, "normal_hours": hours, "false_alarms_per_hour": fa / hours if hours > 0 else float("nan"),
        "repeat_alarms": sum(x.repeat_alarms for x in used),
        "latency_median_s": q(lat, 50), "latency_p95_s": q(lat, 95), "start_error_median_s": q(err, 50),
    }


def bootstrap_event_summary(results: list[RecordEvents], config: EvaluationConfig) -> dict:
    """Percentile intervals of sensitivity, false alarms per hour and median latency, resampling RECORDS (TD-45).
    Needs at least 2 records that are not continuous; resamples without any event give no sensitivity and are skipped (counted)."""
    used = [x for x in results if not x.continuous]
    if len(used) < 2:
        raise EvaluationError("bootstrap by record needs at least 2 records that are not continuous pathology")
    rng = np.random.default_rng(config.bootstrap_seed)
    a = (1.0 - config.confidence) / 2.0
    sens, fah, lat, skipped = [], [], [], 0
    for _ in range(config.bootstrap_n):
        pick = [used[i] for i in rng.integers(0, len(used), size=len(used))]
        p = pool_events(pick)
        if p["n_events"] == 0:
            skipped += 1
            continue
        sens.append(p["sensitivity"])
        if np.isfinite(p["false_alarms_per_hour"]):
            fah.append(p["false_alarms_per_hour"])
        if np.isfinite(p["latency_median_s"]):
            lat.append(p["latency_median_s"])
    if len(sens) < config.bootstrap_n / 2:
        raise EvaluationError(f"{skipped} of {config.bootstrap_n} resamples had no event; the intervals are not reliable")
    ci = lambda v: (float(np.quantile(v, a)), float(np.quantile(v, 1 - a))) if v else (float("nan"), float("nan"))  # noqa: E731
    return {"estimate": pool_events(results), "sensitivity_ci": ci(sens), "false_alarms_per_hour_ci": ci(fah), "latency_median_ci": ci(lat),
            "n_resamples": len(sens), "n_skipped": skipped, "confidence": config.confidence}
