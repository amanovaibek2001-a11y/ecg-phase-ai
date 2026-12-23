"""Detection state machine on streamed validation records (Phase 7, step 7.3; TD-59). VALIDATION records of MIT-BIH only; the test split is not read (R-04).

    python -u scripts\\detect_check.py | Tee-Object -FilePath reports\\detect_check_console.txt

Each validation record is played into `StreamingScorer` (frozen Dense A seed 42, the prototype of TD-53), and its cycle scores go into the `Detector` in two ways of choosing the threshold
(TD-43, TD-48): (a) FIXED: the percentile of the clean normal scores of the OTHER validation records (leave one record out, as in TD-48; the records of the user are not known in advance);
(b) CALIBRATED: that threshold times the ratio median(first N scores of the record) / median(clean normal scores of the other records), within the configured limits; N =
`thresholds.adaptive_cycles` (30) unless `--calibration-cycles` says otherwise. No labels are used by the detector; labels only grade it afterwards.

Three checks and one table:
1. CORRECTNESS: the alarms of the detector (a) equal those of the offline rule `raise_alarms` on the same cycles (identical times and onsets) - for the cycles of the protocol and for all cycles.
2. The same threshold, offline (scores and times of the saved cycle sets, as step 6.4) against streamed (a): the two must be close; the difference is the streaming (the moment a cycle is known).
3. Events (TD-46) for offline, (a) and (b): events found, false alarms per hour, latency. In (b) the first N cycles are not judged: an event inside them counts as missed.
4. What the detector saw live: states, alarms, the event log of one record.
The table is a measurement on 10 validation records, not a proof; there is no confidence interval here and "not shown" is not "no difference".
"""

import argparse
import dataclasses
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ecg_phase_ai.config import ConfigError, load_config
from ecg_phase_ai.datasets import DatasetError, load_mitbih_record, load_protocol
from ecg_phase_ai.detection import Detector, DetectorParams, ThresholdError, percentile_threshold
from ecg_phase_ai.evaluation.events import evaluate_record_events, pool_events, raise_alarms
from ecg_phase_ai.evaluation.experiments import score_record
from ecg_phase_ai.evaluation.metrics import EvaluationError
from ecg_phase_ai.features import load_cycle_set
from ecg_phase_ai.models import ModelError, load_model_checked
from ecg_phase_ai.preprocessing import PreprocessingError
from ecg_phase_ai.streaming import ArraySource, StreamError, StreamingScorer


class Cyc:
    """What `Detector` needs of a scored cycle (the fields of `streaming.CycleScore`)."""

    __slots__ = ("index", "r_sample", "score", "scorable", "known_at")

    def __init__(self, index, r_sample, score, scorable, known_at):
        self.index, self.r_sample, self.score, self.scorable, self.known_at = int(index), int(r_sample), float(score), bool(scorable), int(known_at)


def stream_record(args):
    directory, rid, channel, cycles_dir, model_stem, chunk_ms = args
    config = load_config()
    model = load_model_checked(model_stem, config)
    rec = load_mitbih_record(directory, rid, channel)
    cs = load_cycle_set(cycles_dir, f"mitbih_{rid}")
    scored = score_record(model, cs)
    sc = StreamingScorer(config, rec.fs, model)
    out = []
    for c in ArraySource(rec.signal, rec.fs, chunk_ms, paced=False):
        out += sc.feed(c)
    out += sc.finish()
    cyc = [(c.index, c.r_sample, c.score, c.scorable, c.known_at) for c in out]
    return rid, {"fs": float(rec.fs), "stream": cyc, "scored": scored, "signal_s": len(rec.signal) / rec.fs}


def run(params, cycles):
    d = Detector(params)
    d.feed([Cyc(*c) for c in cycles])
    return d


def evaluate(config, rid, sr, by_index, threshold, fs, skip_until_sample=None):
    """Event result of one record from the STREAMED scores of its labelled cycles (the cycles of the protocol). In (b) the labelled cycles known before the end of the calibration are not judged."""
    keep = [k for k, i in enumerate(sr.index) if int(i) in by_index and np.isfinite(by_index[int(i)][2])]
    sc = np.array([by_index[int(sr.index[k])][2] for k in keep])
    known = np.array([by_index[int(sr.index[k])][4] for k in keep], dtype=np.float64) / fs
    if skip_until_sample is not None:
        sc = np.where(known * fs <= skip_until_sample, 0.0, sc)  # a score of 0 is below any threshold: the cycle is simply not judged
    return evaluate_record_events(rid, sr.label[keep], sr.r_s[keep], sr.rr_next_s[keep], known, sc, threshold, config.evaluation)


def fmt(p):
    f = lambda v, d=3: "nan" if v != v else f"{v:.{d}f}"  # noqa: E731
    return (f"events {p['n_detected']}/{p['n_events']} (sensitivity {f(p['sensitivity'], 2)}), false alarms {p['false_alarms']} = {f(p['false_alarms_per_hour'], 1)}/h over {f(p['normal_hours'], 2)} h, "
            f"latency median {f(p['latency_median_s'], 2)} s (p95 {f(p['latency_p95_s'], 2)}), repeat alarms {p['repeat_alarms']}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", default="data/raw/mitdb")
    parser.add_argument("--protocol", default="data/metadata/mitbih_protocol.json")
    parser.add_argument("--cycles", default="data/processed/cycle_sets")
    parser.add_argument("--model", default="models/autoencoders/mitbih_dense_ae_a_s42", help="stem of the model without extension")
    parser.add_argument("--records", nargs="*", help="default: the validation records of the protocol")
    parser.add_argument("--chunk-ms", type=float, default=50.0)
    parser.add_argument("--calibration-cycles", type=int, default=None, help="N of the calibrated threshold (default thresholds.adaptive_cycles)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", default="experiments/detect_check")
    parser.add_argument("--report", default="reports/detect_check.txt")
    args = parser.parse_args()
    t0 = time.time()
    try:
        config = load_config()
        if args.calibration_cycles is not None:
            config = dataclasses.replace(config, thresholds=dataclasses.replace(config.thresholds, adaptive_cycles=args.calibration_cycles))
        protocol = load_protocol(args.protocol)
        ids = args.records or list(protocol["splits"]["val"])
        if len(ids) < 3:
            raise EvaluationError("leave one record out needs at least 3 records")
        if not Path(args.model + ".pt").exists() and not Path(args.model + ".joblib").exists():
            raise ModelError(f"model not found: {args.model}")
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            data = dict(pool.map(stream_record, [(args.dir, r, protocol["channel"], args.cycles, args.model, args.chunk_ms) for r in ids]))
        data = {r: d for r, d in data.items() if d["scored"] is not None}
        N = config.thresholds.adaptive_cycles
        L = [f"== Detection state machine on streamed validation records: {len(data)} records (test split not opened); model {args.model}; chunk {args.chunk_ms:g} ms; {time.time() - t0:.0f} s",
             f"   k = {config.evaluation.confirm_k} of m = {config.evaluation.confirm_m}, hysteresis {config.evaluation.hysteresis_cycles} cycles (configs/evaluation.yaml); (b) calibrates on the first N = {N} cycles; "
             f"threshold (a) = percentile {config.thresholds.percentile:g} of the clean normal scores of the OTHER records"]
        offline, fixed, calib, bad, rows, sample_log = [], [], [], 0, {}, None
        for rid, d in data.items():
            sr, fs = d["scored"], d["fs"]
            rest = [x["scored"] for r, x in data.items() if r != rid]
            normal = np.concatenate([x.scores[x.clean.astype(bool)] for x in rest])
            t_ref, ref_med = percentile_threshold(normal, config.thresholds), float(np.median(normal))
            all_cyc = d["stream"]
            by_index = {c[0]: c for c in all_cyc if c[3]}
            lab_cyc = [by_index[int(i)] for i in sr.index if int(i) in by_index]
            # 1. correctness: the detector (a) against the offline alarm rule, on the cycles of the protocol and on all scorable cycles
            ok = True
            for name, seq in (("protocol", lab_cyc), ("all", [c for c in all_cyc if c[3] and np.isfinite(c[2])])):
                det = run(DetectorParams.from_config(config, t_ref), seq)
                sc = np.array([c[2] for c in seq])
                off = raise_alarms(sc >= t_ref, [c[4] for c in seq], [c[1] for c in seq], config.evaluation.confirm_k, config.evaluation.confirm_m, config.evaluation.hysteresis_cycles)
                same = [a.raised_at_sample for a in det.alarms] == [int(a.time_s) for a in off] and [a.onset_r_sample for a in det.alarms] == [int(a.onset_s) for a in off]
                ok &= same
                if name == "all":
                    live_a = det
            bad += 0 if ok else 1
            # 2. offline threshold-only result (as step 6.4, with the saved cycle sets) against the streamed (a); 3. (b)
            offline.append(evaluate_record_events(rid, sr.label, sr.r_s, sr.rr_next_s, sr.known_s, sr.scores, t_ref, config.evaluation))
            fixed.append(evaluate(config, rid, sr, by_index, t_ref, fs))
            live_b = run(DetectorParams.from_config(config, t_ref, calibrate=True, reference_median=ref_med), [c for c in all_cyc if c[3] and np.isfinite(c[2])])
            if live_b.calibration_done_at is None:
                calib.append(evaluate(config, rid, sr, by_index, t_ref, fs, skip_until_sample=float("inf")))  # never calibrated: nothing is judged
                t_b = float("nan")
            else:
                t_b = live_b.threshold
                calib.append(evaluate(config, rid, sr, by_index, t_b, fs, skip_until_sample=live_b.calibration_done_at))
            rows[rid] = {"n_cycles_labelled": int(len(sr.index)), "n_stream_scorable": int(len(by_index)), "t_ref": t_ref, "ref_median": ref_med, "ratio": live_b.ratio, "t_b": t_b,
                         "alarms_a_live": len(live_a.alarms), "alarms_b_live": len(live_b.alarms), "equals_offline_rule": bool(ok),
                         "states_a": {s.value: sum(1 for x in [e.to_state for e in live_a.log] if x is s) for s in set(e.to_state for e in live_a.log)}}
            if sample_log is None and len(live_a.log) >= 4:
                sample_log = (rid, live_a.log[:10])
            L.append(f"   record {rid}: threshold (a) {t_ref:.3f}; (b) ratio {live_b.ratio:.2f} -> {t_b:.3f}; live alarms (a) {len(live_a.alarms)}, (b) {len(live_b.alarms)}; "
                     f"detector = offline rule: {'OK' if ok else 'DIFFERENT'}")
        pooled = {"offline (saved cycle sets, step 6.4 way)": pool_events(offline), "streamed, (a) fixed threshold": pool_events(fixed), f"streamed, (b) calibrated on {N} cycles": pool_events(calib)}
        L += ["", "events on the labelled cycles (TD-46), pooled over the records without continuous pathology; the threshold of each record from the others:"]
        L += [f"   {name}: {fmt(p)}" for name, p in pooled.items()]
        if sample_log:
            L += ["", f"event log of record {sample_log[0]} (a), first {len(sample_log[1])} changes (sample = when the cycle is known):"]
            L += [f"   #{e.seq} cycle {e.cycle_index} at sample {e.at_sample}: {e.from_state.value} -> {e.to_state.value} ({e.reason}); score {e.score:.3f}" for e in sample_log[1]]
        L += ["", f"result: the detector equals the offline alarm rule in {len(data) - bad} of {len(data)} records" + ("" if bad == 0 else f"; {bad} DIFFER - a defect to find, not a number to explain away")]
    except (ConfigError, DatasetError, ModelError, StreamError, PreprocessingError, EvaluationError, ThresholdError, OSError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    text = "\n".join(L)
    print(text)
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(text, encoding="utf-8")
    Path(args.out).mkdir(parents=True, exist_ok=True)
    clean = lambda v: None if isinstance(v, float) and v != v else v  # noqa: E731
    (Path(args.out) / "results.json").write_text(json.dumps({"step": "7.3", "split": "val", "experiment": "Detect check", "model": args.model, "calibration_cycles": N, "records": rows,
                                                            "pooled": {k: {a: clean(b) for a, b in v.items()} for k, v in pooled.items()}}, indent=1, default=str), encoding="utf-8")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
