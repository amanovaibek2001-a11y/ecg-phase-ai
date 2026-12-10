"""Why is `dphi_qrs` not defined in some cycles? (Phase 4, step 4.6; train and val only)

    python scripts\\diagnose_phase_features.py                              # MIT-BIH train, features from data\\processed\\phase_features
    python scripts\\diagnose_phase_features.py --splits train val --top 12

Reads the files made by build_phase_features.py (nothing is recomputed, no parameter is changed). For each record and each variant it prints the
share of cycles with `dphi_qrs` not defined (the window R +- 0.04 s must be valid at every sample), and for the records with the largest share
the median of `amp_r`, `amp_max` and `valid_share` of the undefined cycles against the defined ones, and the median RR. The pooled lines tell
whether the undefined cycles are those with a low amplitude at R (a low-amplitude or noisy record) or a few records of a kind.
This is a diagnosis, not a tuning: the QRS window and the mask threshold are not changed on the basis of it.

Two further parts need the raw records (--dir, default data\\raw\\mitdb; both only read, never change anything):
  * by beat type: every cycle is matched to the nearest annotated beat (within --match-ms, default 150 ms) and the share of undefined `dphi_qrs`
    is printed per annotation symbol (N, V, L, R, ...; cycles without a beat nearby are "none"). It shows whether the missing values fall on
    abnormal beats (then an anomaly could hide behind a NaN) or on all beats alike.
  * offsets (--offsets K, default 3 records per variant, 0 = skip): the phase chain is run again on the K records with most undefined cycles
    and, for the undefined cycles, the samples of the window R -+ 0.04 s that are below the mask threshold are counted by offset from R.
    It shows whether the window fails at its edges (before / after R) or in the middle.
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from ecg_phase_ai.config import load_config

from ecg_phase_ai.datasets import DatasetError, load_mitbih_record, load_protocol
from ecg_phase_ai.phase import FEATURE_NAMES, CausalPhaseVariant
from ecg_phase_ai.pipeline import VARIANTS, Pipeline, load_phase_features

COL = {name: i for i, name in enumerate(FEATURE_NAMES)}


def med(a):
    return float(np.median(a)) if len(a) else float("nan")


def diagnose(table, variant):
    """(undefined share, n cycles, medians for undefined, medians for defined, median RR s) of one record and variant."""
    c = table.covered[variant]
    vals, dfn = table.values[variant][c], table.defined[variant][c]
    n = len(vals)
    if n == 0:
        return float("nan"), 0, {}, {}, float("nan")
    bad = ~dfn[:, COL["dphi_qrs"]]
    rr = table.rr_next[c] / table.fs

    def stats(m):
        return {k: med(vals[m, COL[k]]) for k in ("amp_r", "amp_max", "valid_share")}

    return float(bad.mean()), n, stats(bad), stats(~bad), med(rr)


def beat_symbols(table, rec, match_ms):
    """Annotation symbol of the beat nearest to each cycle's R (within `match_ms`), "none" if there is no beat."""
    order = np.argsort(rec.beat_samples)
    s, sym = rec.beat_samples[order], rec.beat_symbols[order]
    tol = int(round(match_ms / 1000.0 * table.fs))
    r = table.r_sample
    k = np.clip(np.searchsorted(s, r), 1, len(s) - 1)
    nearest = np.where(np.abs(s[k - 1] - r) <= np.abs(s[k] - r), k - 1, k)
    ok = np.abs(s[nearest] - r) <= tol
    return np.where(ok, sym[nearest], "none")


def window_validity(config, meta, signal, variant, r_samples):
    """Run the phase chain again; for each R return (valid samples of the window R -+ w, amplitude / reference, or None if outside the output)."""
    fs = meta["fs"]
    pipe = Pipeline(config, fs, scale=meta["reference_scale"], qrs_height=meta["reference_qrs_height"])
    chain = CausalPhaseVariant(config.phase, fs, meta["phase_reference_amplitude"][variant], variant)
    valid, amp, start = [], [], None
    for a in range(0, len(signal), 360):
        out = chain.process(pipe.process(signal[a : a + 360]).signal)
        if len(out.valid):
            start = out.start if start is None else start
            valid.append(out.valid)
            amp.append(out.amplitude)
    valid, amp = np.concatenate(valid), np.concatenate(amp)
    w = max(int(round(config.phase.qrs_half_window_s * fs)), 1)
    rows = []
    for r in r_samples:
        lo, hi = int(r) + chain.shift - w - start, int(r) + chain.shift + w + 1 - start
        rows.append((valid[lo:hi], amp[lo:hi] / meta["phase_reference_amplitude"][variant]) if lo >= 0 and hi <= len(valid) else None)
    return rows, w


BINS = (("-w..-10", -99, -10), ("-9..-5", -9, -5), ("-4..-1", -4, -1), ("0 (R)", 0, 0), ("+1..+4", 1, 4), ("+5..+9", 5, 9), ("+10..+w", 10, 99))


def print_beat_types(args, protocol, split, tables):
    print(f"   -- by beat type ({split}; cycle matched to a beat within {args.match_ms:g} ms)")
    for v in VARIANTS:
        count = defaultdict(lambda: [0, 0])  # symbol -> [cycles, undefined]
        for rid, table in tables.items():
            try:
                rec = load_mitbih_record(args.dir, rid, protocol["channel"])
            except (OSError, DatasetError) as exc:
                print(f"   record {rid}: raw data not read ({exc})")
                continue
            c = table.covered[v]
            sym = beat_symbols(table, rec, args.match_ms)[c]
            bad = ~table.defined[v][c][:, COL["dphi_qrs"]]
            for s, b in zip(sym, bad):
                count[str(s)][0] += 1
                count[str(s)][1] += int(b)
        if not count:
            continue
        total_bad = sum(x[1] for x in count.values())
        print(f"   {v.upper()}: {'symbol':>7} {'cycles':>7} {'undefined':>9} {'undefined %':>11} {'share of all undefined':>23}")
        for s, (n, b) in sorted(count.items(), key=lambda kv: -kv[1][0])[:10]:
            print(f"        {s:>7} {n:7d} {b:9d} {100 * b / n:11.1f} {100 * b / max(total_bad, 1):23.1f}")


def print_offsets(args, protocol, split, tables, config):
    if args.offsets <= 0:
        return
    print(f"   -- where the QRS window fails ({split}; offset in samples from R, window is -w..+w)")
    for v in VARIANTS:
        rank = sorted(tables, key=lambda rid: -float((~tables[rid].defined[v][tables[rid].covered[v]][:, COL["dphi_qrs"]]).sum()))[: args.offsets]
        for rid in rank:
            table = tables[rid]
            c = table.covered[v]
            bad = np.zeros(len(c), dtype=bool)
            bad[c] = ~table.defined[v][c][:, COL["dphi_qrs"]]
            if not bad.any():
                continue
            try:
                rec = load_mitbih_record(args.dir, rid, protocol["channel"])
                rows, w = window_validity(config, _meta(args, rid), rec.signal, v, table.r_sample)
            except (OSError, DatasetError) as exc:
                print(f"   record {rid}: raw data not read ({exc})")
                continue
            idx = [i for i in np.flatnonzero(bad) if rows[i] is not None]
            inv = np.array([~rows[i][0] for i in idx])  # (n, 2w+1) True where the sample is below the mask threshold
            offs = np.arange(-w, w + 1)
            only = {"R itself invalid": int(inv[:, w].sum()), "only before R": int((inv[:, :w].any(1) & ~inv[:, w:].any(1)).sum()),
                    "only after R": int((inv[:, w + 1 :].any(1) & ~inv[:, : w + 1].any(1)).sum()),
                    "both sides, R valid": int((inv[:, :w].any(1) & inv[:, w + 1 :].any(1) & ~inv[:, w]).sum())}
            mismatch = int((~inv.any(1)).sum())  # must be 0: the re-run reproduces the stored flags
            low = np.array([rows[i][1].min() for i in idx])
            print(f"   {v.upper()} record {rid}: {len(idx)} of {int(bad.sum())} undefined cycles re-measured; window 2w+1 = {2 * w + 1} samples")
            print("        " + "; ".join(f"{k}: {100 * n / len(idx):.0f} %" for k, n in only.items()))
            print("        share of undefined cycles with an invalid sample in the offset range: "
                  + "; ".join(f"{name} {100 * inv[:, (offs >= lo) & (offs <= hi)].any(1).mean():.0f} %" for name, lo, hi in BINS))
            if mismatch:
                print(f"        WARNING: {mismatch} cycles have a fully valid window in the re-run (stored flag says undefined)")
            print(f"        lowest amplitude in the window / reference: median {np.median(low):.2f} (threshold {config.phase.mask_min_amplitude:g})")


def _meta(args, rid):
    import json
    return json.loads((Path(args.features) / f"mitbih_{rid}_phase.json").read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--protocol", default="data/metadata/mitbih_protocol.json")
    parser.add_argument("--features", default="data/processed/phase_features")
    parser.add_argument("--splits", nargs="+", default=["train"], choices=["train", "val"], help="the test split is not available here")
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument("--dir", default="data/raw/mitdb", help="raw MIT-BIH records (for beat types and offsets)")
    parser.add_argument("--match-ms", type=float, default=150.0, help="a cycle is matched to an annotated beat within this distance")
    parser.add_argument("--offsets", type=int, default=3, help="records per variant for the offset analysis (0 = skip it)")
    parser.add_argument("--no-beat-types", action="store_true")
    args = parser.parse_args()
    try:
        protocol = load_protocol(args.protocol)
        for split in args.splits:
            print(f"== MIT-BIH {split}")
            rows = {v: [] for v in VARIANTS}
            tables = {}
            for rid in protocol["splits"][split]:
                try:
                    table, _ = load_phase_features(args.features, f"mitbih_{rid}")
                except OSError:
                    print(f"   no features for record {rid}: run build_phase_features.py")
                    continue
                tables[rid] = table
                for v in VARIANTS:
                    rows[v].append((rid, *diagnose(table, v)))
            for v in VARIANTS:
                data = [r for r in rows[v] if r[2] > 0]
                n_all = sum(r[2] for r in data)
                n_bad = sum(r[1] * r[2] for r in data)
                print(f"   {v.upper()}: {len(data)} records, {n_all} cycles, dphi_qrs not defined in {100 * n_bad / max(n_all, 1):.1f} %")
                print(f"   {'record':>7} {'undefined %':>11} {'cycles':>7} | {'amp_r bad/ok':>14} {'amp_max bad/ok':>15} {'valid_share bad/ok':>19} | {'RR s':>5}")
                for rid, share, n, bad, ok, rr in sorted(data, key=lambda r: -r[1])[: args.top]:
                    if share == 0:
                        continue
                    print(f"   {rid:>7} {100 * share:11.1f} {n:7d} | {bad['amp_r']:6.2f}/{ok['amp_r']:<7.2f} {bad['amp_max']:7.2f}/{ok['amp_max']:<7.2f} "
                          f"{bad['valid_share']:8.2f}/{ok['valid_share']:<9.2f} | {rr:5.2f}")
                top = sorted(data, key=lambda r: -r[1] * r[2])[:3]
                total_bad = sum(r[1] * r[2] for r in data)
                print(f"   the 3 records with most undefined cycles hold {100 * sum(r[1] * r[2] for r in top) / max(total_bad, 1):.0f} % of all undefined cycles: "
                      + ", ".join(r[0] for r in top))
                print()
            if tables and not args.no_beat_types:
                print_beat_types(args, protocol, split, tables)
            if tables:
                print_offsets(args, protocol, split, tables, load_config())
            print()
    except (DatasetError, OSError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
