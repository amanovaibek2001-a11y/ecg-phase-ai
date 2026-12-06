"""Draw a synthetic ECG to a PNG file (step 2.1: normal rhythm).

    python scripts\\plot_ecg.py --hr 60 --duration 10 --out data\\generated\\preview_normal.png
"""

import argparse
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ecg_phase_ai.config import ConfigError, load_config  # noqa: E402
from ecg_phase_ai.generator import Morphology, generate_normal_ecg  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hr", type=float, default=None, help="heart rate, bpm (default: configs/generator.yaml)")
    parser.add_argument("--duration", type=float, default=10.0, help="seconds")
    parser.add_argument("--hr-std", type=float, default=None, help="heart-rate std, bpm (default: configs/generator.yaml; 0 = regular)")
    parser.add_argument("--seed", type=int, default=None, help="seed of the RR variability (default: system.seed)")
    parser.add_argument("--out", default="data/generated/preview_normal.png")
    args = parser.parse_args()

    try:
        config = load_config()
    except ConfigError as exc:
        print(f"CONFIG ERROR: {exc}")
        return 1

    hr = args.hr if args.hr is not None else config.generator.heart_rate_bpm
    sim = generate_normal_ecg(config, args.duration, heart_rate_bpm=hr, seed=args.seed, hr_std_bpm=args.hr_std)
    morph = Morphology.default(hr)
    rr = 60.0 / hr

    fig, (top, bottom, rr_ax) = plt.subplots(3, 1, figsize=(11, 10))
    top.plot(sim.time_s, sim.signal, lw=0.9)
    top.plot(sim.r_samples / sim.fs, sim.signal[sim.r_samples], "rv", ms=5, label="R (ground truth)")
    for b in sim.beat_bounds_s:
        top.axvline(b, color="0.85", lw=0.6)
    top.set_title(f"Synthetic ECG (ECGSYN-style model), {hr:g} bpm, fs = {sim.fs:g} Hz - STYLIZED MODEL, NOT A RECORDING")
    top.set_xlabel("time, s")
    top.set_ylabel("arbitrary units (R = 1)")
    top.set_ylim(top.get_ylim()[0], 1.3)
    top.legend(loc="upper right")

    k = min(2, len(sim.r_times_s) - 2)
    t0 = sim.r_times_s[k] - 0.45 * rr
    t1 = sim.r_times_s[k] + 0.65 * rr
    i0, i1 = int(max(0, t0 * sim.fs)), int(min(len(sim.signal), t1 * sim.fs))
    bottom.plot(sim.time_s[i0:i1], sim.signal[i0:i1], lw=1.4)
    for name, theta in zip("PQRST", morph.theta):
        t_wave = sim.r_times_s[k] + theta / (2 * math.pi) * rr
        bottom.axvline(t_wave, color="0.7", ls=":", lw=1)
        bottom.text(t_wave, bottom.get_ylim()[1] * 0.98, name, ha="center", va="top", fontsize=11)
    bottom.set_title("One beat; dotted lines: model angles theta_P, theta_Q, theta_R, theta_S, theta_T")
    bottom.set_xlabel("time, s")
    bottom.set_ylabel("arbitrary units")

    rr_ms = sim.rr_s * 1000.0
    rr_ax.plot(range(1, len(rr_ms) + 1), rr_ms, "o-", ms=3)
    rr_ax.axhline(rr_ms.mean(), color="0.6", ls="--", lw=1)
    rr_ax.set_title(f"RR intervals of the record (mean {rr_ms.mean():.0f} ms, SD {rr_ms.std(ddof=1) if len(rr_ms) > 1 else 0:.1f} ms)")
    rr_ax.set_xlabel("beat number")
    rr_ax.set_ylabel("RR, ms")

    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    print(f"saved: {out}  ({len(sim.signal)} samples, {len(sim.r_samples)} R peaks)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
