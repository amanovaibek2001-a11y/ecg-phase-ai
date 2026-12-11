"""Classical baselines without a neural network (Phase 5, step 5.2, TD-40).

* `PcaReconstruction`  - the error with which a PCA of the normal training cycles restores a cycle
* `IsolationForestModel` - the Isolation Forest of scikit-learn on the same design matrix
* `RuleBaseline`       - the largest relative deviation of the RR intervals and of the R amplitude from the reference of the record

All are trained on clean normal cycles only. Their scores are numbers of the model, not probabilities.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest

from ecg_phase_ai.config import AppConfig, BaselineConfig
from ecg_phase_ai.features import CycleSet
from .base import AnomalyModel, Items, ModelError, Standardizer, design_matrix, signal_columns, stack
from .metadata import common_metadata


class PcaReconstruction(AnomalyModel):
    kind = "pca"

    def __init__(self, config: BaselineConfig, input_variant: str = "a", phase_variant: str = "v1", *, seed: int = 42) -> None:
        super().__init__(input_variant, phase_variant, seed=seed)
        self.config = config
        self.standardizer: Standardizer | None = None
        self.pca: PCA | None = None

    def _fit(self, items: Items) -> None:
        x = stack(items, self.input_variant, self.phase_variant)
        self.standardizer = Standardizer(signal_columns(self.input_variant, self.window_n)).fit(x)
        self.pca = PCA(n_components=self.config.pca_variance, svd_solver="full", random_state=self.seed).fit(self.standardizer.transform(x))

    def _score(self, cs: CycleSet, rows: np.ndarray) -> np.ndarray:
        z = self.standardizer.transform(design_matrix(cs, rows, self.input_variant, self.phase_variant))
        return np.mean((z - self.pca.inverse_transform(self.pca.transform(z))) ** 2, axis=1)

    def params(self) -> dict:
        return {"pca_variance": self.config.pca_variance, "n_components": int(self.pca.n_components_) if self.pca is not None else None}


class IsolationForestModel(AnomalyModel):
    kind = "iforest"

    def __init__(self, config: BaselineConfig, input_variant: str = "a", phase_variant: str = "v1", *, seed: int = 42) -> None:
        super().__init__(input_variant, phase_variant, seed=seed)
        self.config = config
        self.standardizer: Standardizer | None = None
        self.forest: IsolationForest | None = None

    def _fit(self, items: Items) -> None:
        x = stack(items, self.input_variant, self.phase_variant)
        self.standardizer = Standardizer(signal_columns(self.input_variant, self.window_n)).fit(x)
        self.forest = IsolationForest(n_estimators=self.config.forest_trees, max_samples=min(self.config.forest_samples, len(x)),
                                      random_state=self.seed, n_jobs=1).fit(self.standardizer.transform(x))

    def _score(self, cs: CycleSet, rows: np.ndarray) -> np.ndarray:
        return -self.forest.score_samples(self.standardizer.transform(design_matrix(cs, rows, self.input_variant, self.phase_variant)))

    def params(self) -> dict:
        return {"forest_trees": self.config.forest_trees, "forest_samples": self.config.forest_samples}


def reference_rr(cs: CycleSet, reference_s: float) -> float:
    """Reference RR of a record in seconds: the median `rr_prev` of the cycles whose R lies in the first `reference_s` seconds."""
    first = cs.rr_prev[cs.r_sample < reference_s * cs.fs]
    pool = first if len(first) >= 3 else cs.rr_prev
    return float(np.median(pool)) / cs.fs


class RuleBaseline(AnomalyModel):
    """score = max(|RR before / reference RR - 1|, |RR after / reference RR - 1|, |R amplitude - 1|). Nothing is learned; the amplitude is
    already divided by the reference R height, so 1 means "as in the reference"."""

    kind = "rule"
    uses_input = False

    def __init__(self, config: BaselineConfig, *, seed: int = 42) -> None:
        super().__init__("a", "v1", seed=seed)
        self.config = config

    def _fit(self, items: Items) -> None:
        return None

    def _score(self, cs: CycleSet, rows: np.ndarray) -> np.ndarray:
        w = max(int(round(self.config.rule_amplitude_window_s * cs.fs)), 0)
        amp = np.abs(cs.segments[rows][:, cs.pre_n - w:cs.pre_n + w + 1]).max(axis=1)
        ref = reference_rr(cs, self.config.rule_reference_s) * cs.fs
        return np.max(np.stack([np.abs(cs.rr_prev[rows] / ref - 1.0), np.abs(cs.rr_next[rows] / ref - 1.0), np.abs(amp - 1.0)]), axis=0)

    def params(self) -> dict:
        return {"rule_reference_s": self.config.rule_reference_s, "rule_amplitude_window_s": self.config.rule_amplitude_window_s}


# ------------------------------------------------------------------ storage
def save_model(stem, model: AnomalyModel, *, config: AppConfig, extra: dict | None = None) -> Path:
    """`<stem>.joblib` (the model) + `<stem>.json` (metadata, see models.metadata: input, configuration snapshot, training records, seed, versions)."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    meta = {**common_metadata(model, config, stem, extra), "sklearn": sklearn.__version__}
    joblib.dump(model, stem.with_suffix(".joblib"))
    stem.with_suffix(".json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return stem.with_suffix(".joblib")


def load_model(stem) -> AnomalyModel:
    """Load a model; a file made with another scikit-learn version is refused (SRS 27.4: no silent incompatibility)."""
    stem = Path(stem)
    try:
        meta = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
        model = joblib.load(stem.with_suffix(".joblib"))
    except (OSError, ValueError) as exc:
        raise ModelError(f"cannot read the model {stem}: {exc}") from exc
    if meta.get("sklearn") != sklearn.__version__:
        raise ModelError(f"the model was saved with scikit-learn {meta.get('sklearn')}, this is {sklearn.__version__}: train it again")
    if not isinstance(model, AnomalyModel):
        raise ModelError(f"{stem.with_suffix('.joblib')} does not contain a model of this project")
    return model
