"""Accuracy and delay of the causal Hilbert transformer against the FFT reference, by wave segment (Phase 4, step 4.2).

    python scripts\\evaluate_hilbert.py --synthetic data\\generated\\quality_eval                       # train and val, L = 51 101 151 201 301
    python scripts\\evaluate_hilbert.py --synthetic data\\generated\\quality_eval --splits train --lengths 51 101 201
    python scripts\\evaluate_hilbert.py --synthetic data\\generated\\quality_eval --splits train --max-amp 0.05 --max-phase 0.10   # verdict per length

Every record is filtered by the causal preprocessing cascade; the causal transformer (length L) and the offline reference
(`analytic_reference`, FFT over the whole segment, NOT causal) are computed on the filtered signal and compared at the same
moments (the causal output is already aligned: the delay D is only the time it takes to be ready). Margins of 2 s at both ends
of the segment are left out: the reference is distorted there too.

Segments are windows around the annotated / true R peaks (seconds relative to R; approximate, not true wave boundaries):
P -0.20..-0.08, QRS -0.05..+0.05, ST +0.08..+0.16, T +0.16..+0.36. Beats whose RR to a neighbour is below 0.6 s are skipped
so that the windows do not overlap neighbouring waves. "all" is every sample of the segment between the margins.
The records: synthetic: kinds normal / mild / moderate / severe (no artifact records); MIT-BIH: the first --seconds of each record,
normal (N) beats only.

Errors, as fractions of the reference amplitude at R (median of |z_ref| at the R peaks of the record):
    amp    (|z| - |z_ref|) / R amplitude
    q      (Q - Q_ref) / R amplitude
    phase  angle(z * conj(z_ref)), radians, only where |z_ref| >= --mask (default 0.1) of the R amplitude: where the amplitude
           is small the phase is not defined (the share of samples kept is printed)
For each length: median and 95th percentile of the absolute errors, and the delay in ms. With --max-amp / --max-phase a verdict
is printed: p95 of |amp| within --max-amp in P, QRS, ST and T, and p95 of |phase| within --max-phase in QRS only (the phase of the
low-amplitude waves is not reliable, R-02, so it is not required); the limits are chosen on TRAIN before val is looked at. The test split is not available here (R-04).

The reference is the FFT analytic signal of the same signal: "error" means a difference from this reference, not from the true phase.
"""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ecg_phase_ai.config import ConfigError, PhaseConfig, load_config
from ecg_phase_ai.datasets import DatasetError, load_mitbih_record, load_protocol, load_record, load_splits
from ecg_phase_ai.phase import CausalHilbert, PhaseError, analytic_reference
from ecg_phase_ai.preprocessing import CausalFilter, PreprocessingError

SEGMENTS = {"P": (-0.20, -0.08), "QRS": (-0.05, 0.05), "ST": (0.08, 0.16), "T": (0.16, 0.36)}
MARGIN_S = 2.0
MIN_RR_S = 0.6
SYNTHETIC_KINDS = ("normal", "mild", "moderate", "severe")
NAMES = ("P", "QRS", "ST", "T", "all")


def measure(signal, fs, beats, lengths, window, mask, config):
    """{(L, segment): (amp errors, q errors, phase errors where |z_ref| is large, n_samples)} for one record."""
    x = CausalFilter(config.preprocessing, fs).process(np.asarray(signal, dtype=np.float64)).signal
    n = len(x)
    margin = int(MARGIN_S * fs)
    reference = analytic_reference(x)
    zr = reference.i + 1j * reference.q
    beats = np.asarray(beats, dtype=int)
    beats = np.sort(beats[(beats >= margin + int(0.3 * fs)) & (beats < n - margin - int(0.4 * fs))])
    if len(beats) < 3:
        return {}
    rr = np.diff(beats) / fs
    good = np.zeros(len(beats), dtype=bool)
    good[1:-1] = (rr[:-1] >= MIN_RR_S) & (rr[1:] >= MIN_RR_S)
    beats = beats[good]
    if len(beats) < 3:
        return {}
    height = float(np.median(np.abs(zr[beats])))
    if not height > 0:
        return {}
    index = {}
    for name, (a, b) in SEGMENTS.items():
        lo, hi = int(round(a * fs)), int(round(b * fs))
        index[name] = (beats[:, None] + np.arange(lo, hi + 1)[None, :]).ravel()
    index["all"] = np.arange(margin, n - margin)
    result = {}
    for length in lengths:
        out = CausalHilbert(PhaseConfig(hilbert_length=length, window=window), fs).process(x)
        zo = out.i + 1j * out.q
        for name, idx in index.items():
            idx = idx[idx < len(zo)]
            amp = (np.abs(zo[idx]) - np.abs(zr[idx])) / height
            q = (zo[idx].imag - zr[idx].imag) / height
            keep = np.abs(zr[idx]) >= mask * height
            phase = np.angle(zo[idx][keep] * np.conj(zr[idx][keep]))
            result[(length, name)] = (amp, q, phase, len(idx))
    return result


def synthetic_job(job):
    directory, rid, lengths, window, mask, config = job
    record = load_record(directory, rid)
    if record.kind not in SYNTHETIC_KINDS:
        return {}
    return measure(record.signal, record.fs, record.r_samples, lengths, window, mask, config)


def mitbih_job(job):
    directory, rid, channel, lengths, window, mask, config, seconds = job
    rec = load_mitbih_record(directory, rid, channel)
    n = int(seconds * rec.fs)
    beats = rec.beat_samples[(rec.beat_symbols == "N") & (rec.beat_samples < n)]
    return measure(rec.signal[:n], rec.fs, beats, lengths, window, mask, config)


def collect(results):
    table = {}
    for res in results:
        for key, (amp, q, phase, count) in res.items():
            t = table.setdefault(key, [[], [], [], 0])
            t[0].append(amp)
            t[1].append(q)
            t[2].append(phase)
            t[3] += count
    return {k: (np.concatenate(v[0]), np.concatenate(v[1]), np.concatenate(v[2]), v[3]) for k, v in table.items()}


def q95(a):
    return float(np.percentile(np.abs(a), 95)) if len(a) else float("nan")


def med(a):
    return float(np.median(np.abs(a))) if len(a) else float("nan")


def show(title, table, lengths, fs, max_amp, max_phase):
    print(f"== {title}")
    if not table:
        print("   no usable beats")
        return
    print(f"{'segment':>8} {'L':>5} {'delay ms':>9} {'n':>8} | {'|amp| p50':>9} {'p95':>7} | {'|q| p50':>8} {'p95':>7} | {'|phase| p50':>11} {'p95':>7} {'kept':>6}")
    verdict = {length: True for length in lengths}
    for name in NAMES:
        for length in lengths:
            if (length, name) not in table:
                continue
            amp, q, phase, count = table[(length, name)]
            print(f"{name:>8} {length:>5} {1000.0 * ((length - 1) // 2) / fs:9.1f} {count:8d} | {med(amp):9.4f} {q95(amp):7.4f} | "
                  f"{med(q):8.4f} {q95(q):7.4f} | {med(phase):11.4f} {q95(phase):7.4f} {100.0 * len(phase) / max(count, 1):5.0f}%")
            if name != "all":
                if max_amp is not None and not q95(amp) <= max_amp:
                    verdict[length] = False
                if name == "QRS" and max_phase is not None and not q95(phase) <= max_phase:
                    verdict[length] = False
        print()
    if max_amp is not None or max_phase is not None:
        meets = [length for length in lengths if verdict[length]]
        print(f"   limits: p95 |amp| <= {max_amp} in P, QRS, ST, T and p95 |phase| <= {max_phase} rad in QRS; lengths that meet them: {meets or 'none'}"
              + (f"; the shortest: L = {meets[0]} ({1000.0 * ((meets[0] - 1) // 2) / fs:.0f} ms delay)" if meets else ""))
        print()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", default="data/raw/mitdb")
    parser.add_argument("--protocol", default="data/metadata/mitbih_protocol.json")
    parser.add_argument("--synthetic", default=None, help="synthetic dataset directory (also measured)")
    parser.add_argument("--no-mitbih", action="store_true")
    parser.add_argument("--splits", nargs="+", default=["train", "val"], choices=["train", "val"], help="the test split is not available here")
    parser.add_argument("--lengths", nargs="+", type=int, default=[51, 101, 151, 201, 301])
    parser.add_argument("--window", default="hamming", choices=["hamming", "kaiser"])
    parser.add_argument("--seconds", type=float, default=300.0, help="MIT-BIH: use the first this many seconds of each record")
    parser.add_argument("--mask", type=float, default=0.1, help="phase is judged only where |z_ref| >= this share of the R amplitude")
    parser.add_argument("--max-amp", type=float, default=None)
    parser.add_argument("--max-phase", type=float, default=None)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    lengths = sorted(set(args.lengths))
    try:
        config = load_config()
        protocol = None if args.no_mitbih else load_protocol(args.protocol)
        fs_syn = config.signal.sampling_rate_hz
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for split in args.splits:
                if args.synthetic:
                    ids = load_splits(args.synthetic)[split]
                    table = collect(pool.map(synthetic_job, [(args.synthetic, rid, lengths, args.window, args.mask, config) for rid in ids]))
                    show(f"synthetic {split} ({len(ids)} records; window {args.window}; mask {args.mask:g})", table, lengths, fs_syn, args.max_amp, args.max_phase)
                if protocol is not None:
                    ids = protocol["splits"][split]
                    table = collect(pool.map(mitbih_job, [(Path(args.dir), rid, protocol["channel"], lengths, args.window, args.mask, config, args.seconds)
                                                          for rid in ids]))
                    show(f"MIT-BIH {split} ({len(ids)} records, first {args.seconds:g} s, N beats; window {args.window}; mask {args.mask:g})",
                         table, lengths, 360.0, args.max_amp, args.max_phase)
    except (ConfigError, DatasetError, PreprocessingError, PhaseError, OSError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
