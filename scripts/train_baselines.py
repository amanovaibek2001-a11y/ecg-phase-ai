"""Train the classical baselines on clean normal cycles and look at them on validation data (Phase 5, step 5.2; TD-40).

    python scripts\\train_baselines.py --synthetic data\\generated\\quality_eval
    python scripts\\train_baselines.py --synthetic data\\generated\\quality_eval --branches mitbih

Reads the cycle sets of build_cycle_sets.py (`data\\processed\\cycle_sets`). Two branches:
  synthetic  trained on the normal cycles of the synthetic train records; looked at on the synthetic val records and on the MIT-BIH val records
  mitbih     trained on the normal cycles (annotation N, clean window) of the MIT-BIH train records; looked at on the MIT-BIH val records
Models: PCA reconstruction and Isolation Forest on the inputs A, B (V1, V2) and C (V1, V2), and the rule baseline (RR and R amplitude).
Only train and val exist here, the test split is not available (R-04). The numbers are PRELIMINARY CHECKS of the validation data
(ROC-AUC and PR-AUC of normal against pathology windows; artifacts are left out; PR-AUC is to be read against the share of pathology),
not experimental results: the comparison of the inputs with confidence intervals is Exp. 3 (Phase 6). Nothing is tuned on them.
Models and their metadata go to `--out` (models\\baselines).
"""

import argparse
import sys
from pathlib import Path

from ecg_phase_ai.config import ConfigError, load_config
from ecg_phase_ai.datasets import DatasetError, load_protocol, load_splits
from ecg_phase_ai.models.preliminary import evaluate_preliminary, load_sets, train_items
from ecg_phase_ai.models import (
    IsolationForestModel,
    ModelError,
    PcaReconstruction,
    RuleBaseline,
    save_model,
)

INPUTS = (("a", "v1"), ("b", "v1"), ("b", "v2"), ("c", "v1"), ("c", "v2"))


def make_models(config):
    seed = config.system.seed
    for iv, pv in INPUTS:
        yield PcaReconstruction(config.baselines, iv, pv, seed=seed)
        yield IsolationForestModel(config.baselines, iv, pv, seed=seed)
    yield RuleBaseline(config.baselines, seed=seed)


def name_of(model):
    return model.kind + ("" if not model.uses_input else f"_{model.input_variant}" + ("" if model.input_variant == "a" else f"_{model.phase_variant}"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--synthetic", default=None, help="synthetic dataset directory (needed for the branch synthetic)")
    parser.add_argument("--protocol", default="data/metadata/mitbih_protocol.json")
    parser.add_argument("--cycles", default="data/processed/cycle_sets")
    parser.add_argument("--out", default="models/baselines")
    parser.add_argument("--branches", nargs="+", default=["synthetic", "mitbih"], choices=["synthetic", "mitbih"])
    args = parser.parse_args()
    try:
        config = load_config()
        mit = load_protocol(args.protocol)["splits"]
        mit_ids = {s: [f"mitbih_{r}" for r in mit[s]] for s in ("train", "val")}
        syn_ids = load_splits(args.synthetic) if args.synthetic else None
        if "synthetic" in args.branches and syn_ids is None:
            raise ModelError("the branch synthetic needs --synthetic")
        sets = {"mitbih": {s: load_sets(args.cycles, mit_ids[s]) for s in mit_ids}}
        if syn_ids is not None:
            sets["synthetic"] = {s: load_sets(args.cycles, syn_ids[s]) for s in ("train", "val")}
        for branch in args.branches:
            evals = [("synthetic val", sets["synthetic"]["val"])] if branch == "synthetic" else []
            evals.append(("MIT-BIH val", sets["mitbih"]["val"]))
            print(f"== branch {branch}: trained on the normal cycles of the {branch} train records")
            print(f"   {'model':<12} {'train rows':>10} {'records':>7} | " + " | ".join(f"{n:<28}" for n, _ in evals))
            for model in make_models(config):
                items = train_items(sets[branch]["train"], model.input_variant, model.phase_variant, model.uses_input)
                model.fit(items)
                save_model(Path(args.out) / f"{branch}_{name_of(model)}", model, config=config, extra={"branch": branch})
                cells = []
                for _, ev in evals:
                    n, share, auc, ap = evaluate_preliminary(model, ev)
                    cells.append(f"n {n:6d} pos {100 * share:4.1f}% AUC {auc:.3f} PR {ap:.3f}")
                print(f"   {name_of(model):<12} {model.n_train:10d} {len(set(model.train_records)):7d} | " + " | ".join(f"{c:<28}" for c in cells))
            print()
    except (ConfigError, DatasetError, ModelError, OSError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
