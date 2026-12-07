"""Draw a synthetic ECG with injected anomalies and their ground-truth labels (step 2.3).

    python scripts\\plot_anomalies.py --severity moderate --events 3 --duration 120 --seed 3
    python scripts\\plot_anomalies.py --severity severe --types qrs_amplitude st_change --events 2

Top: the whole record with the labelled events shaded. Below: each event (blue) over the same
record without anomalies (grey), so you can see exactly what was changed.
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ecg_phase_ai.config import LEVELS, ConfigError, load_config  # noqa: E402
from ecg_phase_ai.generator import ARTIFACT_TYPES, PATHOLOGY_TYPES, GeneratorError, add_artifacts, generate_anomalous_ecg  # noqa: E402

COLORS = {
    "baseline_wander": "#adb5bd",
    "powerline": "#ced4da",
    "muscle_noise": "#6c757d",
    "dropout": "#343a40",
    "saturation": "#a8dadc",
    "rr_change": "#f4a261",
    "premature_beat": "#e76f51",
    "qrs_amplitude": "#2a9d8f",
    "qrs_morphology": "#8ab17d",
    "st_change": "#9b5de5",
    "missing_component": "#e9c46a",
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--severity", choices=LEVELS, default="moderate")
    parser.add_argument("--events", type=int, default=3)
    parser.add_argument("--types", nargs="+", choices=PATHOLOGY_TYPES, default=None)
    parser.add_argument("--artifacts", type=int, default=0, help="number of artifact episodes (grey shades)")
    parser.add_argument("--artifact-types", nargs="+", choices=ARTIFACT_TYPES, default=None)
    parser.add_argument("--artifact-severity", choices=LEVELS, default=None, help="default: same as --severity")
    parser.add_argument("--duration", type=float, default=120.0, help="seconds")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--out", default="data/generated/preview_anomalies.png")
    args = parser.parse_args()

    try:
        config = load_config()
        record = generate_anomalous_ecg(
            config, args.duration, severity=args.severity, n_events=args.events, types=args.types, seed=args.seed
        )
        reference = generate_anomalous_ecg(
            config, args.duration, severity=args.severity, n_events=0, seed=args.seed
        )
        before_artifacts = record
        if args.artifacts:
            record = add_artifacts(
                config, record, severity=args.artifact_severity or args.severity,
                n_events=args.artifacts, types=args.artifact_types,
            )
    except (ConfigError, GeneratorError) as exc:
        print(f"ERROR: {exc}")
        return 1

    n_panels = max(1, len(record.events))  # one panel per event
    fig = plt.figure(figsize=(12, 3.2 + 2.6 * ((n_panels + 1) // 2)))
    grid = fig.add_gridspec(1 + (n_panels + 1) // 2, 2, height_ratios=[1.2] + [1] * ((n_panels + 1) // 2))

    top = fig.add_subplot(grid[0, :])
    t = record.simulation.time_s
    top.plot(t, record.signal, lw=0.6, color="#1f77b4")
    for e in record.events:
        top.axvspan(e.start_s, e.end_s, color=COLORS[e.anomaly_type], alpha=0.35)
        top.text((e.start_s + e.end_s) / 2, 0.97, f"#{e.event_id}", ha="center", va="top", fontsize=9, transform=top.get_xaxis_transform())
    top.set_title(
        f"Synthetic ECG with injected anomalies, severity: {args.severity}, seed {record.seed} "
        "- STYLIZED MODEL, NOT A RECORDING"
    )
    top.set_xlabel("time, s")
    top.set_ylabel("arbitrary units (R = 1)")

    for index, e in enumerate(record.events):
        ax = fig.add_subplot(grid[1 + index // 2, index % 2])
        t0, t1 = max(0.0, e.start_s - 2.0), min(record.simulation.duration_s, e.start_s + min(e.end_s - e.start_s, 8.0) + 2.0)
        i0, i1 = int(t0 * record.fs), int(t1 * record.fs)
        compare = before_artifacts if e.kind == "artifact" else reference
        aligned = e.kind == "artifact" or abs(
            int(record.simulation.r_samples[e.first_beat - 1]) - int(reference.simulation.r_samples[e.first_beat - 1])
        ) <= 1
        if aligned:
            ax.plot(t[i0:i1], compare.signal[i0:i1], color="0.65", lw=1.0, label="same record without this event")
        else:
            ax.text(0.01, 0.97, "reference not drawn: earlier events shifted the timing", transform=ax.transAxes,
                    fontsize=7, va="top", color="0.4")
        ax.plot(t[i0:i1], record.signal[i0:i1], color="#1f77b4", lw=1.1, label="with anomaly")
        ax.axvspan(e.start_s, min(e.end_s, t1), color=COLORS[e.anomaly_type], alpha=0.25)
        detail = ", ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}" for k, v in e.params.items())
        ax.set_title(f"#{e.event_id} {e.kind}: {e.anomaly_type} ({e.severity})\n{detail}", fontsize=8)
        ax.set_xlabel("time, s")
        if index == 0:
            ax.legend(loc="upper right", fontsize=7)

    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    print(f"saved: {out}")
    for e in record.events:
        print(f"  #{e.event_id} {e.anomaly_type:<18} {e.severity:<9} beats {e.first_beat}-{e.last_beat}  "
              f"{e.start_s:6.1f}-{e.end_s:6.1f} s  samples {e.start_sample}-{e.end_sample}  {e.params}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
