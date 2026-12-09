"""Find out why the block quality check of step 3.2 flags most blocks of real records (step 3.6, D2).

    python scripts\\diagnose_quality_mitbih.py                   # one row per TRAIN record
    python scripts\\diagnose_quality_mitbih.py --records 100 108
    python scripts\\diagnose_quality_mitbih.py --synthetic data\\generated\\quality_eval   # + 10 synthetic train records for comparison
    python scripts\\diagnose_quality_mitbih.py --plot reports\\quality_plots --records 114 221 210 106   # pictures of the worst clean blocks

Only blocks that should be clean are looked at: all beats N and no noise mark within 10 s. For every record it prints

    scale      robust scale of the first 15 s of the filtered signal (the flat check), in signal units
    R          median height of the R peaks of the same segment (the reference of the noise check)
    scale/R    how well the robust scale follows the real size of the QRS complex (synthetic records: about 0.16)
    hf         RMS above 40 Hz divided by the robust scale (the measure used before step 3.6): median and 95%
    hf/R       the same RMS divided by R (the quantity the "noisy" flag compares with quality_hf_qrs_max): median
    run        longest run of consecutive samples exactly at the block maximum or minimum, in samples (the "clipped" flag compares
               with quality_clip_run_s): median and 95%
    flat       share of half-second parts that are nearly flat (the "flat" flag compares with 0.5)
    mains      share of the power above 40 Hz that lies within +-2 Hz of 60 Hz (and of 50 Hz): mains hum in the high band
    step       smallest difference between two different sample values: the resolution of the recording
    flagged    share of these clean blocks flagged (noisy, clipped, flat)

--plot DIR writes one PNG per record (the clean block with the longest run at an extreme, with its neighbours, the same block
without filtering, and the spectrum above 40 Hz of the clean block with the largest noise), to see by eye what the flags react to.

Nothing is tuned here. The test split is not available.
"""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ecg_phase_ai.config import ConfigError, load_config
from ecg_phase_ai.datasets import DatasetError, load_mitbih_record, load_protocol, load_record, load_splits, window_label
from ecg_phase_ai.pipeline import compute_reference
from ecg_phase_ai.preprocessing import CausalFilter, PreprocessingError, QualityAssessor

REFERENCE_S = 15.0
FAR_S = 10.0
HIGH_HZ = 40.0


def mains_share(block, fs, mains_hz):
    """Share of the power above 40 Hz that lies within +-2 Hz of mains_hz (spectrum of the mean-removed block)."""
    spectrum = np.abs(np.fft.rfft(block - np.mean(block))) ** 2
    freqs = np.fft.rfftfreq(len(block), 1.0 / fs)
    high = freqs >= HIGH_HZ
    total = spectrum[high].sum()
    if total <= 0 or mains_hz + 2 >= fs / 2:
        return float("nan")
    return float(spectrum[(freqs >= mains_hz - 2) & (freqs <= mains_hz + 2)].sum() / total)


def diagnose(name, signal, fs, config, is_clean):
    """One row of numbers for a record; is_clean(start, stop) says whether a block should be clean."""
    out = CausalFilter(config.preprocessing, fs).process(np.asarray(signal, dtype=float))
    ref = compute_reference(config, fs, np.asarray(signal, dtype=float)[: int(REFERENCE_S * fs)])
    scale, r_height = ref.scale, ref.qrs_height
    values = np.unique(np.asarray(signal, dtype=float))
    step = float(np.min(np.diff(values))) if len(values) > 1 else float("nan")
    cols = {"hf": [], "hfr": [], "run": [], "flat": [], "m60": [], "m50": [], "noisy": [], "clipped": [], "flat_flag": []}
    for block in QualityAssessor(config.preprocessing, fs, scale, qrs_height=r_height).process(out.raw, out.bad):
        if not is_clean(block.start_sample, block.end_sample):
            continue
        raw = out.raw[block.start_sample : block.end_sample]
        cols["hf"].append(block.hf_qrs * r_height / scale)
        cols["hfr"].append(block.hf_qrs)
        cols["run"].append(block.clip_run)
        cols["flat"].append(block.flat_fraction)
        cols["m60"].append(mains_share(raw, fs, 60.0))
        cols["m50"].append(mains_share(raw, fs, 50.0))
        cols["noisy"].append("noisy" in block.reasons)
        cols["clipped"].append("clipped" in block.reasons)
        cols["flat_flag"].append("flat" in block.reasons)
    n = len(cols["hf"])
    if n == 0:
        return name, None
    q = lambda key, p: float(np.nanpercentile(cols[key], p))
    pct = lambda key: 100.0 * float(np.mean(cols[key]))
    return name, dict(
        n=n, scale=scale, r=r_height, ratio=scale / r_height if r_height > 0 else float("nan"),
        hf50=q("hf", 50), hf95=q("hf", 95), hf_r=q("hfr", 50),
        pl50=q("run", 50), pl95=q("run", 95), fl50=q("flat", 50), m60=q("m60", 50), m50=q("m50", 50), step=step,
        noisy=pct("noisy"), clipped=pct("clipped"), flat=pct("flat_flag"),
    )


def plot_job(job):
    """Save a picture for one record; returns the path."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory, rid, channel, config, outdir = job
    rec = load_mitbih_record(directory, rid, channel)
    fs = rec.fs
    out = CausalFilter(config.preprocessing, fs).process(rec.signal)
    ref = compute_reference(config, fs, rec.signal[: int(REFERENCE_S * fs)])
    clean = []
    for block in QualityAssessor(config.preprocessing, fs, ref.scale, qrs_height=ref.qrs_height).process(out.raw, out.bad):
        centre = 0.5 * (block.start_sample + block.end_sample)
        far = len(rec.noise_samples) == 0 or bool(np.min(np.abs(rec.noise_samples - centre)) > FAR_S * fs)
        if far and window_label(rec, block.start_sample, block.end_sample) == "normal":
            clean.append(block)
    if not clean:
        return rid, None
    worst_plateau = max(clean, key=lambda b: b.clip_run)
    worst_hf = max(clean, key=lambda b: b.hf_qrs)
    fig, axes = plt.subplots(3, 1, figsize=(11, 9))
    a = max(int(worst_plateau.start_sample - 2 * fs), 0)
    b = int(worst_plateau.end_sample + 2 * fs)
    b = min(b, len(rec.signal))
    t = np.arange(a, b) / fs
    axes[0].plot(t, out.signal[a:b], lw=0.8)
    axes[0].axvspan(worst_plateau.start_sample / fs, worst_plateau.end_sample / fs, color="tab:orange", alpha=0.2)
    axes[0].set_title(f"{rid}: filtered signal around the clean block with the longest run at an extreme ({worst_plateau.clip_run} samples)")
    axes[1].plot(t, out.raw[a:b], lw=0.8, color="tab:green")
    axes[1].axvspan(worst_plateau.start_sample / fs, worst_plateau.end_sample / fs, color="tab:orange", alpha=0.2)
    axes[1].set_title("the same part, raw (before filtering)")
    block = out.raw[worst_hf.start_sample : worst_hf.end_sample]
    spectrum = np.abs(np.fft.rfft(block - np.mean(block))) ** 2
    freqs = np.fft.rfftfreq(len(block), 1.0 / fs)
    sel = freqs >= 30
    axes[2].semilogy(freqs[sel], spectrum[sel] + 1e-12)
    for mains in (50.0, 60.0):
        axes[2].axvline(mains, color="tab:red", ls=":", lw=0.8)
    axes[2].set_title(f"spectrum of the clean block with the largest noise (hf/R {worst_hf.hf_qrs:.3f}); dotted: 50 and 60 Hz")
    axes[2].set_xlabel("Hz / s")
    fig.tight_layout()
    Path(outdir).mkdir(parents=True, exist_ok=True)
    path = Path(outdir) / f"quality_{rid}.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return rid, str(path)


def mitbih_job(job):
    directory, rid, channel, config = job
    rec = load_mitbih_record(directory, rid, channel)
    fs = rec.fs

    def is_clean(start, stop):
        centre = 0.5 * (start + stop)
        far = len(rec.noise_samples) == 0 or bool(np.min(np.abs(rec.noise_samples - centre)) > FAR_S * fs)
        return far and window_label(rec, start, stop) == "normal"

    try:
        return diagnose(rid, rec.signal, fs, config, is_clean)
    except PreprocessingError as exc:
        return rid, str(exc)


def synthetic_job(job):
    directory, rid, config = job
    rec = load_record(directory, rid)
    labels = rec.labels
    return diagnose("syn " + rid[-6:], rec.signal, float(rec.fs), config,
                    lambda a, b: not np.any(labels.kind[a:b] != 0))


HEADER = (f"  {'record':<12}{'blocks':>7}{'scale':>9}{'R':>9}{'scale/R':>9}{'hf p50':>8}{'hf p95':>8}{'hf/R':>8}"
          f"{'run p50':>9}{'run p95':>9}{'flat p50':>9}{'m60':>7}{'m50':>7}{'step':>9}{'noisy%':>8}{'clip%':>7}{'flat%':>7}")


def line(name, d):
    if d is None or isinstance(d, str):
        return f"  {name:<12}skipped" + (f" ({d})" if isinstance(d, str) else " (no clean blocks)")
    return (f"  {name:<12}{d['n']:>7}{d['scale']:>9.4f}{d['r']:>9.3f}{d['ratio']:>9.3f}{d['hf50']:>8.3f}{d['hf95']:>8.3f}{d['hf_r']:>8.3f}"
            f"{d['pl50']:>9.1f}{d['pl95']:>9.1f}{d['fl50']:>9.3f}{d['m60']:>7.2f}{d['m50']:>7.2f}{d['step']:>9.4f}"
            f"{d['noisy']:>8.1f}{d['clipped']:>7.1f}{d['flat']:>7.1f}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", default="data/raw/mitdb")
    parser.add_argument("--protocol", default="data/metadata/mitbih_protocol.json")
    parser.add_argument("--splits", nargs="+", default=["train"], choices=["train", "val"], help="the test split is not available here")
    parser.add_argument("--records", nargs="+", default=None)
    parser.add_argument("--synthetic", default=None, help="synthetic dataset directory: 10 train records are added for comparison")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--plot", default=None, metavar="DIR", help="save a picture per record into DIR (default records: 114 221 210 106)")
    args = parser.parse_args()
    try:
        config = load_config()
        protocol = load_protocol(args.protocol)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            if args.plot:
                ids = args.records or ["114", "221", "210", "106"]
                for rid, path in pool.map(plot_job, [(Path(args.dir), r, protocol["channel"], config, args.plot) for r in ids]):
                    print(f"  record {rid}: " + (path if path else "no clean blocks"))
                return 0
            for split in args.splits:
                ids = args.records or protocol["splits"][split]
                print(f"== MIT-BIH {split}: blocks that should be clean (all beats N, no noise mark within {FAR_S:g} s)")
                print(HEADER)
                for name, d in pool.map(mitbih_job, [(Path(args.dir), rid, protocol["channel"], config) for rid in ids]):
                    print(line(name, d))
            if args.synthetic:
                ids = load_splits(args.synthetic)["train"][:10]
                print("== synthetic train records (clean blocks: no artifact and no pathology sample)")
                print(HEADER)
                for name, d in pool.map(synthetic_job, [(args.synthetic, rid, config) for rid in ids]):
                    print(line(name, d))
    except (ConfigError, DatasetError, PreprocessingError, OSError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
