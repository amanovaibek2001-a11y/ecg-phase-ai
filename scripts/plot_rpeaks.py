"""Show the R-peak detector at work (step 3.3).

    python scripts\\plot_rpeaks.py
    python scripts\\plot_rpeaks.py --seed 7 --out reports\\rpeaks.png

Three records, 12 s each: normal; severe premature beat; noise and artifacts. Grey line = filtered signal
(what the detector sees after the causal filters), green marks = true R, blue triangles = detections (placed at
the detected R position), red cross = false detection, orange circle = missed beat. The text shows the latency.
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ecg_phase_ai.config import ConfigError, load_config  # noqa: E402
from ecg_phase_ai.cycle_analysis import RPeakDetector  # noqa: E402
from ecg_phase_ai.generator import GeneratorError, generate_anomalous_ecg, generate_artifact_ecg, generate_normal_ecg  # noqa: E402
from ecg_phase_ai.preprocessing import CausalFilter, PreprocessingError  # noqa: E402


def run(config, signal):
    fs = config.signal.sampling_rate_hz
    out = CausalFilter(config.preprocessing, fs).process(signal)
    beats = RPeakDetector(config.rpeak, fs).process(out.raw)
    return out.signal, beats


def window_for(truth, kind_mask, fs, length_s, n):
    """Start of a window centred on the first interesting beat (or the middle of the record)."""
    centre = int(truth[kind_mask][0]) if np.any(kind_mask) else n // 2
    return int(np.clip(centre - length_s * fs // 2, 0, n - length_s * fs))


def panel(ax, title, filtered, beats, truth, start, length, fs, tol):
    stop = start + length
    t = np.arange(start, stop) / fs
    ax.plot(t, filtered[start:stop], color="0.55", lw=0.8)
    found = np.array([b.sample for b in beats])
    used = set()
    for r in truth[(truth >= start) & (truth < stop)]:
        c = [(abs(f - r), j) for j, f in enumerate(found) if j not in used and abs(f - r) <= tol]
        ax.axvline(r / fs, color="tab:green", lw=0.8, alpha=0.6)
        if c:
            used.add(min(c)[1])
        else:
            ax.plot(r / fs, filtered[r], "o", mfc="none", mec="tab:orange", ms=11, mew=1.8)
    for j, b in enumerate(beats):
        if start <= b.sample < stop:
            if j in used:
                ax.plot(b.sample / fs, filtered[b.sample], "v", color="tab:blue", ms=7)
                ax.text(b.sample / fs, filtered[b.sample] + 0.12, f"{(b.detected_at - b.sample) / fs * 1000:.0f} ms", fontsize=6, ha="center")
            else:
                ax.plot(b.sample / fs, filtered[b.sample], "x", color="tab:red", ms=9, mew=2)
    ax.set_title(title, fontsize=10, loc="left")
    ax.set_ylabel("mV (filtered)")
    ax.set_xlim(start / fs, stop / fs)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--duration", type=float, default=12.0, help="window length, s")
    parser.add_argument("--out", default="reports/rpeaks.png")
    parser.add_argument("--config-dir", default=None)
    args = parser.parse_args()
    try:
        config = load_config(args.config_dir)
        fs = config.signal.sampling_rate_hz
        tol = int(round(0.05 * fs))
        length = int(round(args.duration * fs))

        normal = generate_normal_ecg(config, 60.0, heart_rate_bpm=72.0, seed=args.seed)
        premature = generate_anomalous_ecg(config, 150.0, severity="severe", n_events=3, types=["premature_beat"], seed=args.seed)
        noisy = generate_artifact_ecg(config, 150.0, severity="severe", n_events=3, types=["muscle_noise", "baseline_wander", "powerline"], seed=args.seed)

        cases = [("Normal, 72 bpm", normal.signal, normal.r_samples, np.zeros(len(normal.signal), bool))]
        for title, rec, kind in (("Severe premature beat", premature, 1), ("Noise and artifacts", noisy, 2)):
            cases.append((title, rec.signal, rec.simulation.r_samples, rec.labels.kind == kind))

        fig, axes = plt.subplots(len(cases), 1, figsize=(12, 3.2 * len(cases)))
        for ax, (title, signal, truth, mask) in zip(axes, cases):
            truth = np.asarray(truth, dtype=int)
            filtered, beats = run(config, signal)
            filtered = (filtered - np.median(filtered)) / (1.4826 * np.median(np.abs(filtered - np.median(filtered))) + 1e-12) * 0.164
            start = window_for(truth, mask[truth] if mask.any() else np.zeros(len(truth), bool), fs, args.duration, len(signal))
            panel(ax, title, filtered, beats, truth, start, length, fs, tol)
        axes[-1].set_xlabel("time, s")
        fig.suptitle("R-peak detector: green = true R, blue = detections (with latency), red x = false, orange o = missed", fontsize=10)
        fig.tight_layout()
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=130)
        print(f"saved {out}")
    except (ConfigError, GeneratorError, PreprocessingError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
