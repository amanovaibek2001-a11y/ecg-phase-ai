"""Streaming against offline (Phase 7, step 7.2; TD-58). VALIDATION records of MIT-BIH only; the test split is not read (R-04).

    python -u scripts\\stream_check.py | Tee-Object -FilePath reports\\stream_check_console.txt

For each validation record and each chunk length the record is played into `StreamingScorer` (frozen model, default Dense A seed 42, the prototype of TD-53) and the scores are
compared with the OFFLINE scores of the same model on the saved cycle sets (`data/processed/cycle_sets`): the same cycles must be scored, the moment each cycle is known must be
identical, and the scores must agree (relative 1e-4). Nothing is trained or tuned; a difference is a defect to find, not a number to explain away. The run also reports the warm-up
(15 s of reference signal; no score before that) and, as a basis for Exp. 7 (NOT a latency result), the wall time of the processing per second of signal.
"""

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ecg_phase_ai.config import ConfigError, load_config
from ecg_phase_ai.datasets import DatasetError, load_mitbih_record, load_protocol
from ecg_phase_ai.features import load_cycle_set, ready_at
from ecg_phase_ai.models import ModelError, load_model_checked
from ecg_phase_ai.models.base import usable_rows
from ecg_phase_ai.preprocessing import PreprocessingError
from ecg_phase_ai.streaming import ArraySource, StreamError, StreamingScorer

RTOL, ATOL = 1e-4, 1e-7


def check_record(args):
    directory, rid, channel, cycles_dir, model_stem, chunk_ms_list = args
    config = load_config()
    model = load_model_checked(model_stem, config)
    rec = load_mitbih_record(directory, rid, channel)
    cs = load_cycle_set(cycles_dir, f"mitbih_{rid}")
    rows = np.flatnonzero(usable_rows(cs, model.input_variant, model.phase_variant))
    off = np.asarray(model.score(cs, rows), dtype=np.float64)
    known = ready_at(cs, model.input_variant, model.phase_variant if model.input_variant != "a" else "v1")[rows]
    result = []
    for ms in chunk_ms_list:
        sc = StreamingScorer(config, rec.fs, model)
        out, t0 = [], time.perf_counter()
        for c in ArraySource(rec.signal, rec.fs, ms, paced=False):
            out += sc.feed(c)
        tail = sc.finish()
        wall = time.perf_counter() - t0
        got = {c.index: c for c in out if c.scorable}
        want = cs.index[rows]
        missing = sorted(set(want.tolist()) - set(got))
        extra = sorted(set(got) - set(want.tolist()))
        common = [k for k, i in enumerate(want) if int(i) in got]
        s = np.array([got[int(want[k])].score for k in common])
        diff = np.abs(s - off[common]) if len(common) else np.zeros(0)
        rel = diff / np.maximum(np.abs(off[common]), 1e-12) if len(common) else np.zeros(0)
        kn = np.array([got[int(want[k])].known_at for k in common])
        result.append({"chunk_ms": ms, "n_offline": int(len(rows)), "n_stream": int(len(got)), "missing": len(missing), "extra": len(extra), "n_tail": len(tail),
                       "max_abs_diff": float(diff.max()) if len(diff) else 0.0, "max_rel_diff": float(rel.max()) if len(rel) else 0.0,
                       "known_equal": bool(np.array_equal(kn, known[common])), "scores_equal": bool(np.allclose(s, off[common], rtol=RTOL, atol=ATOL)),
                       "wall_s": wall, "signal_s": len(rec.signal) / rec.fs, "feed_ms_max": 1000 * max(sc.feed_seconds) if sc.feed_seconds else 0.0,
                       "score_s": sc.score_seconds, "samples": int(len(rec.signal))})
    return rid, result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", default="data/raw/mitdb")
    parser.add_argument("--protocol", default="data/metadata/mitbih_protocol.json")
    parser.add_argument("--cycles", default="data/processed/cycle_sets")
    parser.add_argument("--model", default="models/autoencoders/mitbih_dense_ae_a_s42", help="stem of the model without extension")
    parser.add_argument("--records", nargs="*", help="default: the validation records of the protocol")
    parser.add_argument("--chunk-ms", nargs="+", type=float, default=[50.0, 37.0, 20.0])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", default="experiments/stream_check")
    parser.add_argument("--report", default="reports/stream_check.txt")
    args = parser.parse_args()
    t0 = time.time()
    try:
        protocol = load_protocol(args.protocol)
        ids = args.records or list(protocol["splits"]["val"])
        if not Path(args.model + ".pt").exists() and not Path(args.model + ".joblib").exists():
            raise ModelError(f"model not found: {args.model}")
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = dict(pool.map(check_record, [(args.dir, r, protocol["channel"], args.cycles, args.model, args.chunk_ms) for r in ids]))
    except (ConfigError, DatasetError, ModelError, StreamError, PreprocessingError, OSError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    L = [f"== Streaming against offline: {len(ids)} validation records (test split not opened); model {args.model}; chunks {args.chunk_ms} ms; {time.time() - t0:.0f} s",
         f"   criteria: the same cycles scored, the same moment each cycle is known, scores equal (relative {RTOL:g}); warm-up 15 s before the first score"]
    bad = 0
    for rid, rows in results.items():
        for r in rows:
            ok = r["missing"] == 0 and r["extra"] == 0 and r["known_equal"] and r["scores_equal"]
            bad += 0 if ok else 1
            L.append(f"   record {rid} chunk {r['chunk_ms']:g} ms: offline {r['n_offline']} / stream {r['n_stream']} cycles, missing {r['missing']}, extra {r['extra']}, "
                     f"max abs diff {r['max_abs_diff']:.2e}, max rel diff {r['max_rel_diff']:.2e}, known_at equal {r['known_equal']}: {'OK' if ok else 'DIFFERENT'}")
    allr = [r for rows in results.values() for r in rows]
    sig, wall = sum(r["signal_s"] for r in allr), sum(r["wall_s"] for r in allr)
    L += ["", f"processing time (one machine, {args.workers} processes in parallel, a basis for Exp. 7, not a latency): {wall:.0f} s of work for {sig:.0f} s of signal "
          f"({wall / sig:.3f} s per second of signal); the slowest single feed call (one machine; which call it was is not recorded) {max(r['feed_ms_max'] for r in allr):.0f} ms",
          f"result: {'streaming equals offline in all ' + str(len(allr)) + ' runs' if bad == 0 else str(bad) + ' of ' + str(len(allr)) + ' runs DIFFER'}"]
    text = "\n".join(L)
    print(text)
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(text, encoding="utf-8")
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "results.json").write_text(json.dumps({"step": "7.2", "split": "val", "experiment": "Stream check", "model": args.model, "tolerance_rel": RTOL, "records": results}, indent=1), encoding="utf-8")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
