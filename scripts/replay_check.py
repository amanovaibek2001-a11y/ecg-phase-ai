"""Check of the signal sources and the ring buffer (Phase 7, step 7.1; TD-57). Only reads records; trains and decides nothing; the test split is not read.

    python scripts\\replay_check.py
    python scripts\\replay_check.py --records 100 101 --chunk-ms 20 50 100 37 --paced-seconds 20 --speed 20

For each record (default: the validation records of the protocol) and each chunk length the record is played back in chunks into the ring buffer, a reader takes what is new
after every chunk, and the samples put together are compared with the original BIT FOR BIT; `lost` must be 0 and the chunks must follow each other without gaps. Then a slow
reader with a SMALL buffer (100 samples) is simulated so that samples really are overwritten: they must be COUNTED (taken + lost = total, lost > 0), and the last `capacity` samples are compared with the end of the record. With
`--paced-seconds` the first record is played in (scaled) real time and the lateness of the chunks is reported (a wait that is too short or a busy machine shows up here).
"""

import argparse
import sys
import time

import numpy as np

from ecg_phase_ai.config import ConfigError, load_config
from ecg_phase_ai.datasets import DatasetError, load_mitbih_record, load_protocol
from ecg_phase_ai.streaming import ArraySource, RingBuffer, StreamError


def play(rec, chunk_ms, capacity_n):
    src = ArraySource(rec.signal, rec.fs, chunk_ms, name=rec.record_id, paced=False)
    ring, parts, starts, n_chunks, expected = RingBuffer(capacity_n), [], [], 0, 0
    for c in src:
        n_chunks += 1
        if c.start != expected:
            return {"ok": False, "why": f"chunk {n_chunks} starts at {c.start}, expected {expected}"}
        expected = c.stop
        ring.push(c)
        s, d = ring.read_new()
        starts.append(s)
        parts.append(d)
    got = np.concatenate(parts)
    same = len(got) == len(rec.signal) and np.array_equal(got, rec.signal)
    tail = ring.latest(capacity_n)
    return {"ok": bool(same and ring.lost == 0 and np.array_equal(tail, rec.signal[-len(tail):])), "n_chunks": n_chunks, "chunk_n": src.chunk_n, "lost": ring.lost,
            "samples": len(got), "equal": bool(same), "why": "" if same else "the samples differ"}


def slow_reader(rec, chunk_ms, capacity_n=100, every=40):
    """A reader that is too slow for a SMALL buffer (100 samples, a read every 40 chunks): samples are overwritten before they are read, and every one must be counted."""
    src = ArraySource(rec.signal, rec.fs, chunk_ms, paced=False)
    ring, taken, i = RingBuffer(capacity_n), 0, 0
    for c in src:
        ring.push(c)
        i += 1
        if i % every == 0:
            taken += len(ring.read_new()[1])
    taken += len(ring.read_new()[1])
    return {"taken": taken, "lost": ring.lost, "total": ring.total, "consistent": taken + ring.lost == ring.total and ring.lost > 0}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", default="data/raw/mitdb")
    parser.add_argument("--protocol", default="data/metadata/mitbih_protocol.json")
    parser.add_argument("--records", nargs="*", help="record ids; default: the validation records of the protocol")
    parser.add_argument("--chunk-ms", nargs="+", type=float, default=[20.0, 50.0, 100.0, 37.0])
    parser.add_argument("--paced-seconds", type=float, default=0.0, help="play the first record in scaled real time for this many seconds of signal (0: skip)")
    parser.add_argument("--speed", type=float, default=20.0, help="speed of the paced run (1 = real time)")
    args = parser.parse_args()
    try:
        config = load_config()
        ids = args.records or list(load_protocol(args.protocol)["splits"]["val"])
        channel = load_protocol(args.protocol)["channel"]
        capacity_n_for = lambda fs: max(1, int(round(config.streaming.ring_buffer_s * fs)))  # noqa: E731
        print(f"== Replay check: {len(ids)} records, chunks {args.chunk_ms} ms, ring buffer {config.streaming.ring_buffer_s:g} s (configs/streaming.yaml)")
        bad = 0
        first = None
        for rid in ids:
            rec = load_mitbih_record(args.dir, rid, channel)
            first = first or rec
            row = []
            for ms in args.chunk_ms:
                r = play(rec, ms, capacity_n_for(rec.fs))
                bad += 0 if r["ok"] else 1
                row.append(f"{ms:g} ms: {'identical' if r['ok'] else 'FAILED ' + r['why']} ({r.get('n_chunks', '?')} chunks, lost {r.get('lost', '?')})")
            s = slow_reader(rec, args.chunk_ms[0])
            bad += 0 if s["consistent"] else 1
            print(f"   record {rid} ({len(rec.signal)} samples, {rec.fs:g} Hz): " + "; ".join(row))
            print(f"      slow reader (buffer of 100 samples, a read every 40 chunks of {args.chunk_ms[0]:g} ms): taken {s['taken']}, lost and counted {s['lost']}, total {s['total']}: {'consistent' if s['consistent'] else 'INCONSISTENT'}")
        if args.paced_seconds > 0 and first is not None:
            n = int(args.paced_seconds * first.fs)
            src = ArraySource(first.signal[:n], first.fs, config.streaming.chunk_ms, name=first.record_id, speed=args.speed)
            t0 = time.monotonic()
            chunks = sum(1 for _ in src)
            wall = time.monotonic() - t0
            print(f"   paced run: {args.paced_seconds:g} s of record {first.record_id} at speed {args.speed:g} in {wall:.2f} s (expected {args.paced_seconds / args.speed:.2f} s); "
                  f"{chunks} chunks, {src.late_chunks} late, worst lateness {1000 * src.max_lateness_s:.1f} ms")
        print(f"result: {'all checks passed' if bad == 0 else str(bad) + ' check(s) FAILED'}")
        return 0 if bad == 0 else 1
    except (ConfigError, DatasetError, StreamError, OSError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
