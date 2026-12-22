"""Train the LSTM and CNN-LSTM autoencoders of K consecutive cycles on MIT-BIH (Phase 6, step 6.9, Exp. 4; TD-55).

    python scripts\\train_sequence_models.py --archs lstm --ks 5 --inputs a --seeds 42      (one model: how long does it take?)
    python scripts\\train_sequence_models.py                                                  (all: 2 architectures x K 1, 5, 10 x inputs A, C x seeds 42, 43, 44)

Reads the cycle sets of build_cycle_sets.py (`data\\processed\\cycle_sets`) and the MIT-BIH protocol. Training: windows of K clean normal cycles in a row of the
MIT-BIH TRAIN records; early stopping on such windows of the VAL records (reconstruction error, no labels). The test split is not used (R-04).
A model that already exists in --out is skipped (the run can be repeated after an interruption); --force trains it again. Models and their
JSON go to --out (default models\\sequence), one per architecture, K, input and seed, named mitbih_<kind>_k<K>_<input>[_<phase>]_s<seed>.
The ROC-AUC and PR-AUC that are printed are PRELIMINARY CHECKS on the VAL records (cycles that have a complete window, artifacts left out),
not the result of Exp. 4: the comparison of K and of the architectures with intervals is the next step. Sizes and training values are in
configs\\model.yaml and configs\\training.yaml (fixed in advance, not tuned).
"""

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from ecg_phase_ai.config import ConfigError, load_config
from ecg_phase_ai.datasets import DatasetError, load_protocol
from ecg_phase_ai.features import LABEL_NORMAL, LABEL_PATHOLOGY
from ecg_phase_ai.models import ModelError
from ecg_phase_ai.models.autoencoder import save_autoencoder
from ecg_phase_ai.models.base import usable_rows
from ecg_phase_ai.models.preliminary import load_sets, train_items
from ecg_phase_ai.models.sequence import CnnLstmAutoencoder, LstmAutoencoder
from ecg_phase_ai.training import TrainingError

ARCHS = {"lstm": LstmAutoencoder, "cnn_lstm": CnnLstmAutoencoder}


def model_name(model, seed):
    phase = "" if model.input_variant == "a" else f"_{model.phase_variant}"
    return f"mitbih_{model.kind}_k{model.context_k}_{model.input_variant}{phase}_s{seed}"


def preliminary(model, sets):
    """(labelled cycles, share without a complete window, ROC-AUC, PR-AUC) on the cycles that have a complete window."""
    scores, y, labelled = [], [], 0
    for cs in sets:
        rows = np.flatnonzero(usable_rows(cs, model.input_variant, model.phase_variant) & np.isin(cs.label, (LABEL_NORMAL, LABEL_PATHOLOGY)))
        if not len(rows):
            continue
        s = model.score(cs, rows)
        labelled += len(rows)
        keep = np.isfinite(s)
        scores.append(s[keep])
        y.append(cs.label[rows][keep] == LABEL_PATHOLOGY)
    if not scores or not sum(map(len, scores)):
        return labelled, float("nan"), float("nan"), float("nan")
    s, y = np.concatenate(scores), np.concatenate(y)
    lost = 1.0 - len(s) / labelled
    if y.all() or not y.any():
        return labelled, lost, float("nan"), float("nan")
    return labelled, lost, float(roc_auc_score(y, s)), float(average_precision_score(y, s))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--protocol", default="data/metadata/mitbih_protocol.json")
    parser.add_argument("--cycles", default="data/processed/cycle_sets")
    parser.add_argument("--out", default="models/sequence")
    parser.add_argument("--archs", nargs="+", default=["lstm", "cnn_lstm"], choices=list(ARCHS))
    parser.add_argument("--ks", nargs="+", type=int, default=[1, 5, 10], help="windows of K cycles")
    parser.add_argument("--inputs", nargs="+", default=["a", "c"], choices=["a", "b", "c"], help="CNN-LSTM serves a and c only")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--phase", default="v1", choices=["v1", "v2"])
    parser.add_argument("--epochs", type=int, default=None, help="upper limit of epochs (default: configs\\training.yaml)")
    parser.add_argument("--device", default=None, choices=["auto", "cpu", "cuda"], help="default: configs\\system.yaml")
    parser.add_argument("--force", action="store_true", help="train again the models that already exist")
    args = parser.parse_args()
    try:
        config = load_config()
        training = replace(config.training, epochs=args.epochs) if args.epochs else config.training
        device = args.device or config.system.device
        splits = load_protocol(args.protocol)["splits"]
        sets = {s: load_sets(args.cycles, [f"mitbih_{r}" for r in splits[s]]) for s in ("train", "val")}
        plan = [(a, k, iv, seed) for a in args.archs for k in args.ks for iv in args.inputs for seed in args.seeds if not (a == "cnn_lstm" and iv == "b")]
        out = Path(args.out)
        print(f"MIT-BIH train {len(sets['train'])} records, val {len(sets['val'])} records; {len(plan)} models planned; device {device}; test split not used")
        print(f"{'model':<40} {'windows':>8} {'val':>6} {'params':>8} {'best/run':>9} {'sec':>6} | {'val cycles':>10} {'no window':>9} {'AUC':>6} {'PR':>6}")
        started, trained, devices = time.perf_counter(), 0, set()
        for arch, k, iv, seed in plan:
            model = ARCHS[arch](config.model, training, iv, args.phase, context_k=k, seed=seed, device=device)
            name = model_name(model, seed)
            if (out / name).with_suffix(".pt").exists() and not args.force:
                print(f"{name:<40} exists, skipped")
                continue
            model.fit(train_items(sets["train"], iv, args.phase), train_items(sets["val"], iv, args.phase))
            save_autoencoder(out / name, model, config=config, extra={"branch": "mitbih", "step": "6.9"})
            p = model.params()
            devices.add(p["device"])
            trained += 1
            n, lost, auc, ap = preliminary(model, sets["val"])
            print(f"{name:<40} {p['n_windows']:8d} {p['n_val']:6d} {p['n_parameters']:8d} {p['best_epoch']:4d}/{p['epochs_run']:<4d} {p['train_seconds']:6.0f} | "
                  f"{n:10d} {100 * lost:8.1f}% {auc:6.3f} {ap:6.3f}", flush=True)
            if p["stopped_early"] is False:
                print(f"   (!) {name}: the limit of {training.epochs} epochs was reached before early stopping")
        print(f"trained {trained} of {len(plan)} models in {time.perf_counter() - started:.0f} s; device: {', '.join(sorted(devices)) or '-'}; folder {out}")
    except (ConfigError, DatasetError, ModelError, TrainingError, OSError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
