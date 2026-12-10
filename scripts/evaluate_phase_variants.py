"""Properties of the phase variants V1 (wide band), V2 (narrow band) and V3 (cycle phase) by wave segment (Phase 4, step 4.4).

    python scripts\\evaluate_phase_variants.py --synthetic data\\generated\\quality_eval                      # train and val, bands 5-15 3-20 8-20
    python scripts\\evaluate_phase_variants.py --synthetic data\\generated\\quality_eval --splits train --bands 5-15 4-12

Every record is filtered by the causal cascade. For V1 (the Hilbert length of configs/phase.yaml) and for each band of V2 the analytic
signal is computed by the causal chain and, per segment around the R peaks (P, QRS, ST, T as in evaluate_hilbert.py; beats with RR below
0.6 s skipped; 2 s margins; synthetic: kinds normal / mild / moderate / severe; MIT-BIH: first --seconds, N beats), two numbers are given:

    defined   share of samples where the phase is defined: amplitude >= --mask (0.1) of the amplitude of the SAME variant at the R peaks
    stable    "phase stability": for each offset from R the unit vectors exp(j phase) of the beats are averaged, the length of the mean
              vector (1 = the same phase at this offset in every beat, 0 = random); the median over the offsets of the segment, only
              from offsets where at least 10 beats are defined. For normal beats of one record the shape repeats, so a high value only
              means that the phase is a repeatable function of the time from R (not that it is correct); it is NOT detection quality.
    delay     the delay of the chain in ms: Hilbert (L - 1) / 2 samples plus, for V2, the group delay of the band-pass at the band centre.

V3 (phase of the cardiac cycle) is made from the R peaks of the causal detector: the segment between R[k] and R[k+1] is known when R[k+1] is
decided; the printed numbers are the time from R[k+1] to the decision (the detector delay) and from R[k] to the moment the whole segment is
known (RR + the detector delay), and the phase error of the samples caused by an error of 50 ms in the position of R (2 pi 0.05 / RR).

Choose the band on TRAIN only, check it on val; the test split is not available here (R-04). These are properties of the signal, not the
quality of anomaly detection (that is Exp. 3).
"""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import evaluate_hilbert as eh
from ecg_phase_ai.config import ConfigError, load_config
from ecg_phase_ai.cycle_analysis import RPeakDetector
from ecg_phase_ai.datasets import DatasetError, load_mitbih_record, load_protocol, load_record, load_splits
from ecg_phase_ai.phase import CausalPhaseVariant, CyclePhaseBuilder, PhaseError
from ecg_phase_ai.preprocessing import CausalFilter, PreprocessingError

MIN_BEATS_PER_OFFSET = 10


def parse_bands(items):
    bands = []
    for item in items:
        low, high = item.split("-")
        bands.append((float(low), float(high)))
    return bands


def usable_beats(beats, n, fs):
    margin = int(eh.MARGIN_S * fs)
    beats = np.asarray(beats, dtype=int)
    beats = np.sort(beats[(beats >= margin + int(0.3 * fs)) & (beats < n - margin - int(0.4 * fs))])
    if len(beats) < 3:
        return beats[:0]
    rr = np.diff(beats) / fs
    good = np.zeros(len(beats), dtype=bool)
    good[1:-1] = (rr[:-1] >= eh.MIN_RR_S) & (rr[1:] >= eh.MIN_RR_S)
    return beats[good]


def stability(z_valid_phase, beats_valid):
    """Median over offsets of the length of the mean unit vector; rows = beats, columns = offsets; NaN = not defined."""
    unit = np.where(beats_valid, np.exp(1j * z_valid_phase), 0.0)
    count = beats_valid.sum(axis=0)
    ok = count >= MIN_BEATS_PER_OFFSET
    if not ok.any():
        return float("nan")
    return float(np.median(np.abs(unit.sum(axis=0)[ok]) / count[ok]))


def measure(signal, fs, beats, variants, mask, config):
    """{(variant name, segment): (defined, n, stability, delay_ms)} and the V3 delays for one record."""
    filt = CausalFilter(config.preprocessing, fs).process(np.asarray(signal, dtype=np.float64))
    x = filt.signal
    beats = usable_beats(beats, len(x), fs)
    if len(beats) < MIN_BEATS_PER_OFFSET:
        return {}, None
    result = {}
    for name, phase_config, variant in variants:
        chain = CausalPhaseVariant(phase_config, fs, 1.0, variant)
        out = chain.process(x)
        z = out.i + 1j * out.q
        shift = chain.shift  # the band-pass of V2 puts the QRS later than R: look there (fixed after the first run, see METHODOLOGY 6.4)
        height = float(np.median(np.abs(z[np.minimum(beats + shift, len(z) - 1)])))
        if not height > 0:
            continue
        defined_all = np.abs(z) >= mask * height
        phase = np.angle(z)
        delay_ms = 1000.0 * (chain.delay / fs + chain.band_delay_s)
        for seg, (a, b) in eh.SEGMENTS.items():
            offsets = np.arange(int(round(a * fs)), int(round(b * fs)) + 1)
            idx = beats[:, None] + shift + offsets[None, :]
            ok = idx < len(z)
            idx = np.where(ok, idx, 0)
            valid = defined_all[idx] & ok
            result[(name, seg)] = (int(valid.sum()), int(valid.size), stability(phase[idx], valid), delay_ms)
    # V3: the R peaks of the causal detector
    detected = RPeakDetector(config.rpeak, fs).process(filt.raw)
    segments = CyclePhaseBuilder().process(sorted(detected, key=lambda p: p.sample))
    v3 = None
    if segments:
        rr = np.array([s.end - s.start for s in segments], dtype=float)
        v3 = (np.array([s.known_at - s.end for s in segments], dtype=float) / fs, rr / fs, 2.0 * np.pi * 0.05 / (rr / fs))
    return result, v3


def synthetic_job(job):
    directory, rid, variants, mask, config = job
    record = load_record(directory, rid)
    if record.kind not in eh.SYNTHETIC_KINDS:
        return {}, None
    return measure(record.signal, record.fs, record.r_samples, variants, mask, config)


def mitbih_job(job):
    directory, rid, channel, variants, mask, config, seconds = job
    rec = load_mitbih_record(directory, rid, channel)
    n = int(seconds * rec.fs)
    beats = rec.beat_samples[(rec.beat_symbols == "N") & (rec.beat_samples < n)]
    return measure(rec.signal[:n], rec.fs, beats, variants, mask, config)


def show(title, results, names):
    print(f"== {title}")
    table, v3 = {}, []
    for res, v in results:
        for key, (k, n, s, d) in res.items():
            t = table.setdefault(key, [0, 0, [], d])
            t[0] += k
            t[1] += n
            if np.isfinite(s):
                t[2].append(s)
        if v is not None:
            v3.append(v)
    if not table:
        print("   no usable beats")
        return
    print(f"{'segment':>8} {'variant':>12} {'delay ms':>9} {'defined':>8} {'stable p50':>11} {'(records)':>10}")
    for seg in eh.SEGMENTS:
        for name in names:
            if (name, seg) not in table:
                continue
            k, n, s, d = table[(name, seg)]
            print(f"{seg:>8} {name:>12} {d:9.1f} {100.0 * k / max(n, 1):7.0f}% {np.median(s) if s else float('nan'):11.3f} {len(s):10d}")
        print()
    if v3:
        delay = np.concatenate([v[0] for v in v3])
        rr = np.concatenate([v[1] for v in v3])
        err = np.concatenate([v[2] for v in v3])
        print(f"   V3 (cycle phase; {len(delay)} segments): R[k+1] -> decision, ms: p50 {1000 * np.median(delay):.0f}, p95 {1000 * np.percentile(delay, 95):.0f}; "
              f"R[k] -> whole segment known, ms: p50 {1000 * np.median(rr + delay):.0f}, p95 {1000 * np.percentile(rr + delay, 95):.0f}; "
              f"phase error for a 50 ms shift of R, rad: p50 {np.median(err):.2f}, p95 {np.percentile(err, 95):.2f}")
        print()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", default="data/raw/mitdb")
    parser.add_argument("--protocol", default="data/metadata/mitbih_protocol.json")
    parser.add_argument("--synthetic", default=None)
    parser.add_argument("--no-mitbih", action="store_true")
    parser.add_argument("--splits", nargs="+", default=["train", "val"], choices=["train", "val"], help="the test split is not available here")
    parser.add_argument("--bands", nargs="+", default=["5-15", "3-20", "8-20"], help="V2 bands, Hz: low-high")
    parser.add_argument("--seconds", type=float, default=300.0)
    parser.add_argument("--mask", type=float, default=0.1)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    try:
        config = load_config()
        variants = [("V1", config.phase, "v1")]
        from dataclasses import replace

        for low, high in parse_bands(args.bands):
            variants.append((f"V2 {low:g}-{high:g}", replace(config.phase, narrow_low_hz=low, narrow_high_hz=high), "v2"))
        names = [v[0] for v in variants]
        protocol = None if args.no_mitbih else load_protocol(args.protocol)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for split in args.splits:
                if args.synthetic:
                    ids = load_splits(args.synthetic)[split]
                    res = list(pool.map(synthetic_job, [(args.synthetic, rid, variants, args.mask, config) for rid in ids]))
                    show(f"synthetic {split} ({len(ids)} records; mask {args.mask:g})", res, names)
                if protocol is not None:
                    ids = protocol["splits"][split]
                    res = list(pool.map(mitbih_job, [(Path(args.dir), rid, protocol["channel"], variants, args.mask, config, args.seconds) for rid in ids]))
                    show(f"MIT-BIH {split} ({len(ids)} records, first {args.seconds:g} s, N beats; mask {args.mask:g})", res, names)
    except (ConfigError, DatasetError, PreprocessingError, PhaseError, OSError, KeyError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
