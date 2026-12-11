"""Train the Dense or the 1D Conv autoencoder on clean normal cycles and look at it on validation data (Phase 5, steps 5.3 and 5.4; TD-41, TD-42).

    python scripts\\train_autoencoder.py --synthetic data\\generated\\quality_eval
    python scripts\\train_autoencoder.py --synthetic data\\generated\\quality_eval --arch conv
    python scripts\\train_autoencoder.py --synthetic data\\generated\\quality_eval --arch conv --seeds 42 43 44

Reads the cycle sets of build_cycle_sets.py (`data\\processed\\cycle_sets`). Two branches, as in train_baselines.py:
  synthetic  trained on the normal cycles of the synthetic train records; early stopping on the normal cycles of the synthetic val records;
             looked at on the synthetic val records and on the MIT-BIH val records
  mitbih     trained on the normal cycles of the MIT-BIH train records; early stopping on the normal cycles of the MIT-BIH val records;
             looked at on the MIT-BIH val records
Inputs: A (ECG window + RR), B (phase features V1) and C (both, V1); the phase variant can be changed with --phase. The Conv autoencoder
needs the ECG window, so it serves A and C only (B stays with the Dense autoencoder). With several --seeds every seed is trained and a summary
(mean and range of AUC and PR over the seeds) is printed: it shows how much of a difference is just the seed.
Sizes and training values are in configs\\model.yaml and configs\\training.yaml (fixed in advance, not tuned); device and seed in system.yaml.
Only train and val exist here, the test split is not available (R-04). The numbers are PRELIMINARY CHECKS (ROC-AUC and PR-AUC of normal
against pathology windows, artifacts left out), not experimental results; the comparison of the inputs with several seeds and confidence
intervals is Exp. 3 (Phase 6). NOTE: the normal cycles of the val records that stop the training (choice of the epoch) are also part of the val
check of the same branch (synthetic val in the branch synthetic, MIT-BIH val in the branch mitbih), so those numbers are somewhat optimistic;
the MIT-BIH val numbers of the branch synthetic are not affected. Models, their history and metadata go to `--out` (models\\autoencoders).
"""

import argparse
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

from ecg_phase_ai.config import ConfigError, load_config
from ecg_phase_ai.datasets import DatasetError, load_protocol, load_splits
from ecg_phase_ai.models import ModelError
from ecg_phase_ai.models.autoencoder import ConvAutoencoder, DenseAutoencoder, save_autoencoder
from ecg_phase_ai.models.preliminary import evaluate_preliminary, load_sets, train_items
from ecg_phase_ai.training import TrainingError


def name_of(model):
    return f"{model.kind}_{model.input_variant}" + ("" if model.input_variant == "a" else f"_{model.phase_variant}")


def spread(values):
    return f"{sum(values) / len(values):.3f} ({min(values):.3f}-{max(values):.3f})"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--synthetic", default=None, help="synthetic dataset directory (needed for the branch synthetic)")
    parser.add_argument("--protocol", default="data/metadata/mitbih_protocol.json")
    parser.add_argument("--cycles", default="data/processed/cycle_sets")
    parser.add_argument("--out", default="models/autoencoders")
    parser.add_argument("--branches", nargs="+", default=["synthetic", "mitbih"], choices=["synthetic", "mitbih"])
    parser.add_argument("--arch", default="dense", choices=["dense", "conv"])
    parser.add_argument("--inputs", nargs="+", default=None, choices=["a", "b", "c"], help="default: a b c for dense, a c for conv")
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="default: the seed of configs\\system.yaml")
    parser.add_argument("--phase", default="v1", choices=["v1", "v2"])
    parser.add_argument("--epochs", type=int, default=None, help="upper limit of epochs (default: configs\\training.yaml)")
    parser.add_argument("--device", default=None, choices=["auto", "cpu", "cuda"], help="default: configs\\system.yaml")
    args = parser.parse_args()
    try:
        config = load_config()
        inputs = args.inputs or (["a", "b", "c"] if args.arch == "dense" else ["a", "c"])
        if args.arch == "conv" and "b" in inputs:
            raise ModelError("the Conv autoencoder needs the ECG window: use the inputs a and c (b belongs to the Dense autoencoder)")
        seeds = args.seeds or [config.system.seed]
        cls = DenseAutoencoder if args.arch == "dense" else ConvAutoencoder
        training = replace(config.training, epochs=args.epochs) if args.epochs else config.training
        device = args.device or config.system.device
        mit = load_protocol(args.protocol)["splits"]
        mit_ids = {s: [f"mitbih_{r}" for r in mit[s]] for s in ("train", "val")}
        syn_ids = load_splits(args.synthetic) if args.synthetic else None
        if "synthetic" in args.branches and syn_ids is None:
            raise ModelError("the branch synthetic needs --synthetic")
        sets = {"mitbih": {s: load_sets(args.cycles, mit_ids[s]) for s in mit_ids}}
        if syn_ids is not None:
            sets["synthetic"] = {s: load_sets(args.cycles, syn_ids[s]) for s in ("train", "val")}
        devices = set()
        for branch in args.branches:
            evals = [("synthetic val", sets["synthetic"]["val"])] if branch == "synthetic" else []
            evals.append(("MIT-BIH val", sets["mitbih"]["val"]))
            print(f"== branch {branch}: {args.arch} autoencoder trained on the normal cycles of the {branch} train records, early stopping on the {branch} val records")
            print(f"   {'model':<14} {'seed':>4} {'train':>6} {'val':>5} {'params':>7} {'best/run':>9} {'sec':>5} | " + " | ".join(f"{n:<28}" for n, _ in evals))
            found = defaultdict(list)
            for iv in inputs:
                for seed in seeds:
                    model = cls(config.model, training, iv, args.phase, seed=seed, device=device)
                    model.fit(train_items(sets[branch]["train"], iv, args.phase), train_items(sets[branch]["val"], iv, args.phase))
                    suffix = f"_s{seed}" if len(seeds) > 1 else ""
                    save_autoencoder(Path(args.out) / f"{branch}_{name_of(model)}{suffix}", model, config=config, extra={"branch": branch})
                    p = model.params()
                    devices.add(p["device"])
                    cells = []
                    for ev_name, ev in evals:
                        n, share, auc, ap = evaluate_preliminary(model, ev)
                        found[(name_of(model), ev_name)].append((auc, ap))
                        cells.append(f"n {n:6d} pos {100 * share:4.1f}% AUC {auc:.3f} PR {ap:.3f}")
                    print(f"   {name_of(model):<14} {seed:4d} {model.n_train:6d} {p['n_val']:5d} {p['n_parameters']:7d} {p['best_epoch']:4d}/{p['epochs_run']:<4d} "
                          f"{p['train_seconds']:5.0f} | " + " | ".join(f"{c:<28}" for c in cells))
                    if p["stopped_early"] is False:
                        print(f"   (!) {name_of(model)} seed {seed}: the limit of {training.epochs} epochs was reached before early stopping")
            if len(seeds) > 1:
                print(f"   over {len(seeds)} seeds, mean (min-max):")
                for (name, ev_name), vals in found.items():
                    print(f"   {name:<14} {ev_name:<14} AUC {spread([v[0] for v in vals])}   PR {spread([v[1] for v in vals])}")
            print()
        print(f"device: {', '.join(sorted(devices))}; seeds {seeds}")
    except (ConfigError, DatasetError, ModelError, TrainingError, OSError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
