"""Show what the causal preprocessing does (steps 3.1 and 3.2).

    python scripts\\plot_preprocessing.py
    python scripts\\plot_preprocessing.py --severity severe --duration 60 --seed 5

Panel 1: frequency response (gain and group delay) of the filter cascade.
Panel 2: a few seconds of ECG with baseline wander and mains interference, before and after filtering.
Panel 3: a record with artifact episodes: the signal and the blocks flagged by the quality check
         (red = flagged, with the reason; grey shades = true artifact episodes from the injection log).
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ecg_phase_ai.config import LEVELS, ConfigError, load_config  # noqa: E402
from ecg_phase_ai.generator import GeneratorError, generate_artifact_ecg, generate_normal_ecg  # noqa: E402
from ecg_phase_ai.pipeline import compute_reference  # noqa: E402
from ecg_phase_ai.preprocessing import (  # noqa: E402
    CausalFilter,
    PreprocessingError,
    QualityAssessor,
    frequency_response,
    offline_reference,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--severity", choices=LEVELS, default="moderate", help="level of the artifact episodes")
    parser.add_argument("--duration", type=float, default=90.0, help="seconds of the artifact record")
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--out", default="data/generated/preview_preprocessing.png")
    args = parser.parse_args()

    try:
        config = load_config()
        pre = config.preprocessing
        fs = config.signal.sampling_rate_hz

        # panel 2: ECG + wander + mains
        base = generate_normal_ecg(config, 30.0, heart_rate_bpm=70.0, seed=args.seed)
        t = np.arange(len(base.signal)) / fs
        dirty = base.signal + 0.5 * np.sin(2 * np.pi * 0.25 * t) + 0.15 * np.sin(2 * np.pi * pre.notch_hz * t)
        cleaned = CausalFilter(pre, fs).process(dirty).signal
        zero_phase = offline_reference(dirty, pre, fs)

        # panel 3: artifacts + quality
        record = generate_artifact_ecg(config, args.duration, severity=args.severity, n_events=4, seed=args.seed)
        out = CausalFilter(pre, fs).process(record.signal)
        ref = compute_reference(config, fs, record.signal[: int(15 * fs)])
        blocks = QualityAssessor(pre, fs, ref.scale, qrs_height=ref.qrs_height).process(out.raw, out.bad)
        freqs = np.geomspace(0.05, fs / 2 * 0.95, 400)
        gain, delay = frequency_response(pre, fs, freqs)
    except (ConfigError, GeneratorError, PreprocessingError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    fig, axes = plt.subplots(3, 1, figsize=(12, 11))

    ax = axes[0]
    ax.semilogx(freqs, 20 * np.log10(np.maximum(gain, 1e-6)), color="#2a9d8f", label="gain, dB")
    ax.set_ylim(-60, 5)
    ax.set_xlabel("frequency, Hz")
    ax.set_ylabel("gain, dB")
    ax2 = ax.twinx()
    ax2.semilogx(freqs, np.clip(delay * 1000, -50, 500), color="#e76f51", label="group delay, ms")
    ax2.set_ylim(-50, 500)
    ax2.set_ylabel("group delay, ms (near the notch it is not meaningful)")
    ax.set_title("Causal filter cascade: frequency response (delay depends on frequency)")
    ax.grid(alpha=0.3)

    ax = axes[1]
    window = slice(int(2 * fs), int(10 * fs))
    ax.plot(t[window], dirty[window], color="#adb5bd", lw=0.8, label="input: ECG + wander + mains")
    ax.plot(t[window], zero_phase[window], color="#6c757d", lw=1.0, ls="--", label="offline zero-phase reference (not causal)")
    ax.plot(t[window], cleaned[window], color="#2a9d8f", lw=1.2, label="causal output (delayed by about 10 ms)")
    ax.set_xlabel("time, s")
    ax.set_ylabel("units of the model (R = 1)")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title("Filtering")

    ax = axes[2]
    t2 = np.arange(len(record.signal)) / fs
    ax.plot(t2, out.raw, color="#495057", lw=0.5)
    for e in record.events:
        if e.kind == "artifact":
            ax.axvspan(e.start_s, e.end_s, color="#ced4da", alpha=0.6)
            ax.text(e.start_s, ax.get_ylim()[1] * 0.9, e.anomaly_type, fontsize=7, va="top")
    for b in blocks:
        if not b.ok:
            ax.axvspan(b.start_sample / fs, b.end_sample / fs, ymin=0.0, ymax=0.08, color="#d62828")
    ax.set_xlabel("time, s")
    ax.set_ylabel("raw signal")
    ax.set_title("Signal quality: grey = true artifact episodes (injection log); red strips = blocks flagged by the check")

    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=130)
    flagged = [b for b in blocks if not b.ok]
    print(f"saved: {args.out}")
    print(f"blocks: {len(blocks)}, flagged: {len(flagged)}")
    for b in flagged[:12]:
        print(f"  {b.start_sample / fs:6.1f}-{b.end_sample / fs:6.1f} s  {', '.join(b.reasons)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
