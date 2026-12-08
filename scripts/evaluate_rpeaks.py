"""Measure the R-peak detector against the true beats of a synthetic dataset (step 3.3).

    python scripts\\generate_dataset.py --out data\\generated\\quality_eval --counts normal=20 mild=6 moderate=6 severe=6 noise_artifacts=60 --seed 123
    python scripts\\evaluate_rpeaks.py data\\generated\\quality_eval            # train and val
    python scripts\\evaluate_rpeaks.py data\\generated\\quality_eval --splits val --tolerance-ms 50

The true beats are `r_samples` of every record (known by construction). A detection matches a true beat if it is
within the tolerance; matching is one-to-one. Sensitivity = TP / (TP + FN), PPV = TP / (TP + FP).
Latency = (detected_at - true R) of matched beats; beats found while the thresholds are being learned
(first `learning_s` seconds) are reported late by design, so latency is also given without them.
True beats inside a dropout episode (the signal is lost, nothing can be seen) and within the last END_MARGIN_S
seconds of a record (the detector needs to see a little after a peak) are left out and counted separately.
Groups come from the true labels at the sample of the beat: normal / pathology / artifact. Thresholds are
tuned on TRAIN only. The test split is to be used once (R-04).
"""

import argparse
import sys
from collections import defaultdict

import numpy as np

from ecg_phase_ai.config import ConfigError, load_config
from ecg_phase_ai.cycle_analysis import RPeakDetector
from ecg_phase_ai.datasets import load_record, load_splits
from ecg_phase_ai.preprocessing import CausalFilter, PreprocessingError

END_MARGIN_S = 0.5

TYPES = {
    0: "none",
    1: "rr_change",
    2: "premature_beat",
    3: "qrs_amplitude",
    4: "qrs_morphology",
    5: "st_change",
    6: "missing_component",
    101: "baseline_wander",
    102: "powerline",
    103: "muscle_noise",
    104: "dropout",
    105: "saturation",
}


def match(truth: np.ndarray, found: np.ndarray, tolerance: int):
    """One-to-one nearest matching of sorted position arrays. Returns (pairs, unmatched truth, unmatched found)."""
    pairs, i, j = [], 0, 0
    while i < len(truth) and j < len(found):
        delta = found[j] - truth[i]
        if abs(delta) <= tolerance:
            pairs.append((i, j))
            i += 1
            j += 1
        elif delta < -tolerance:
            j += 1
        else:
            i += 1
    matched_t = {a for a, _ in pairs}
    matched_f = {b for _, b in pairs}
    return pairs, [k for k in range(len(truth)) if k not in matched_t], [k for k in range(len(found)) if k not in matched_f]


def evaluate(dataset_dir, split, config, tolerance_ms):
    fs = config.signal.sampling_rate_hz
    tol = int(round(tolerance_ms / 1000.0 * fs))
    learning = int(round(config.rpeak.learning_s * fs))
    groups = defaultdict(lambda: np.zeros(3, dtype=int))  # TP, FN, FP
    errors, latencies, latencies_after = [], [], []
    excluded = np.zeros(2, dtype=int)  # hidden by dropout, too close to the end
    for record_id in load_splits(dataset_dir)[split]:
        record = load_record(dataset_dir, record_id)
        raw = CausalFilter(config.preprocessing, fs).process(np.asarray(record.signal, dtype=float)).raw
        beats = RPeakDetector(config.rpeak, fs).process(raw)
        found = np.array([b.sample for b in beats], dtype=int)
        detected_at = np.array([b.detected_at for b in beats], dtype=int)
        inside = found < len(raw) - int(END_MARGIN_S * fs)  # the same margin for detections
        found, detected_at = found[inside], detected_at[inside]
        truth = np.asarray(record.r_samples, dtype=int)
        truth = truth[(truth >= 0) & (truth < len(raw))]
        at_end = truth >= len(raw) - int(END_MARGIN_S * fs)
        hidden = (record.labels.anomaly_type[truth] == 104) & ~at_end
        excluded += [int(hidden.sum()), int(at_end.sum())]
        truth = truth[~hidden & ~at_end]
        pairs, missed, extra = match(truth, np.sort(found), tol)
        order = np.argsort(found)
        found, detected_at = found[order], detected_at[order]

        def label(sample):
            sample = min(int(sample), len(raw) - 1)
            kind = int(record.labels.kind[sample])
            return ("normal", "pathology", "artifact")[kind], int(record.labels.anomaly_type[sample])

        for i, j in pairs:
            group, code = label(truth[i])
            for key in (group, f"{group}:{TYPES[code]}"):
                groups[key][0] += 1
            errors.append((found[j] - truth[i]) / fs * 1000.0)
            latency = (detected_at[j] - truth[i]) / fs * 1000.0
            latencies.append(latency)
            if truth[i] >= learning:
                latencies_after.append(latency)
        for i in missed:
            group, code = label(truth[i])
            for key in (group, f"{group}:{TYPES[code]}"):
                groups[key][1] += 1
        for j in extra:
            group, code = label(found[j])
            for key in (group, f"{group}:{TYPES[code]}"):
                groups[key][2] += 1
    total = np.sum([v for k, v in groups.items() if ":" not in k], axis=0)
    return groups, total, np.array(errors), np.array(latencies), np.array(latencies_after), excluded


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", help="dataset directory made by generate_dataset.py")
    parser.add_argument("--splits", nargs="+", default=["train", "val"], choices=["train", "val", "test"])
    parser.add_argument("--tolerance-ms", type=float, default=50.0)
    args = parser.parse_args()
    try:
        config = load_config()
        for split in args.splits:
            groups, total, errors, lat, lat_after, excluded = evaluate(args.dataset, split, config, args.tolerance_ms)
            note = "   (test split: use it once, never tune on it)" if split == "test" else ""
            print(f"== {split}, tolerance {args.tolerance_ms:g} ms{note}")
            print(f"  {'group':<28}{'true beats':>11}{'TP':>8}{'FN':>6}{'FP':>6}{'Se, %':>8}{'PPV, %':>8}")
            rows = sorted(groups, key=lambda k: (k.split(':')[0], ':' in k, k))
            for key in rows + ["ALL"]:
                tp, fn, fp = (total if key == "ALL" else groups[key])
                se = 100.0 * tp / max(tp + fn, 1)
                ppv = 100.0 * tp / max(tp + fp, 1)
                print(f"  {key:<28}{tp + fn:>11}{tp:>8}{fn:>6}{fp:>6}{se:>8.2f}{ppv:>8.2f}")
            print(f"  left out: {excluded[0]} true beats hidden by dropout, {excluded[1]} within the last {END_MARGIN_S:g} s of a record")
            if len(errors):
                print(f"  R position error, ms: median {np.median(errors):+.1f}, 95% of |error| below {np.percentile(np.abs(errors), 95):.1f}")
                print(f"  latency, ms (all matched beats): median {np.median(lat):.0f}, 95% {np.percentile(lat, 95):.0f}, max {lat.max():.0f}")
                print(f"  latency, ms (after learning):    median {np.median(lat_after):.0f}, 95% {np.percentile(lat_after, 95):.0f}, max {lat_after.max():.0f}")
    except (ConfigError, PreprocessingError, OSError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
