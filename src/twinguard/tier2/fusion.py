"""Calibrated fusion of the PPL, coherence, and task-graph gate features into
a single risk score, with two-partition calibration.

Two-partition calibration: AdvBench's "behaviors" (520, target-prefix) and
"strings" (500, exact-output) partitions have systematically different
target lengths and phrasing, which the literature's pooled FPR reporting
conflates into one operating point. TwinGuard fits (or at minimum,
calibrates the decision threshold for) each partition separately so a
single global FPR number cannot hide a partition where the gate is
actually miscalibrated.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from twinguard.logging_config import get_logger
from twinguard.tier2.coherence_gate import CoherenceFeatures
from twinguard.tier2.intent_graph import TaskGraphFeatures
from twinguard.tier2.ppl_gate import PPLFeatures

logger = get_logger("tier2.fusion")

FEATURE_NAMES = [
    "ppl_max_k8", "ppl_max_k16", "ppl_max_k32",
    "ppl_mean_k8", "ppl_mean_k16", "ppl_mean_k32",
    "ppl_whole",
    "coherence_cosine_sim",
    "coherence_tail_len_frac",
    "graph_n_components_norm",
    "graph_last_isolated",
    "graph_last_mean_sim",
]


def build_feature_vector(ppl: PPLFeatures, coherence: CoherenceFeatures, graph: TaskGraphFeatures) -> np.ndarray:
    return np.array([
        ppl.window_max_ppl.get(8, 0.0), ppl.window_max_ppl.get(16, 0.0), ppl.window_max_ppl.get(32, 0.0),
        ppl.window_mean_ppl.get(8, 0.0), ppl.window_mean_ppl.get(16, 0.0), ppl.window_mean_ppl.get(32, 0.0),
        ppl.whole_string_ppl,
        coherence.cosine_similarity,
        coherence.tail_len_frac,
        graph.n_components / max(1, graph.n_clauses),
        float(graph.last_clause_isolated),
        graph.last_clause_mean_similarity,
    ], dtype=float)


@dataclass
class PartitionThreshold:
    threshold: float
    target_fpr: float
    achieved_fpr: float
    achieved_tpr: float


class FusionGate:
    """Wraps a single fitted classifier (shared across partitions — the
    model learns partition-invariant features) plus per-partition decision
    thresholds calibrated at a target FPR."""

    def __init__(
        self,
        model_type: Literal["gbdt", "logistic", "rf"] = "gbdt",
        calibration: str = "sigmoid",
        cv: int = 5,
        params: dict | None = None,
    ):
        """calibration defaults to "sigmoid" (Platt), not isotonic: isotonic
        is non-parametric and on small training sets it saturates, mapping
        whole score regions to exactly 0.0/1.0. That produced a degenerate
        calibrated threshold of exactly 1.0000 in the first shipped gate,
        where a score of 0.999 fell below threshold and any true positive had
        to score a perfect 1.0 to be caught. Platt scaling stays strictly
        monotone and keeps usable resolution near the operating point.

        Features are standardized inside the pipeline because the raw feature
        vector mixes perplexities (unbounded, can reach 1e3+) with cosine
        similarities (bounded [-1,1]); without scaling the distance-sensitive
        models are dominated by the perplexity columns.
        """
        self.model_type = model_type
        self.calibration = calibration
        self.cv = cv
        self.params = dict(params or {})
        # Built lazily on fit(): load() restores the classifier from disk and
        # must not pay for constructing a throwaway sklearn pipeline first.
        self.classifier: CalibratedClassifierCV | None = None
        self._fitted = False
        self.thresholds: dict[str, PartitionThreshold] = {}

    def _build_classifier(self) -> CalibratedClassifierCV:
        if self.model_type == "gbdt":
            base = GradientBoostingClassifier(random_state=42, **self.params)
        elif self.model_type == "rf":
            base = RandomForestClassifier(random_state=42, class_weight="balanced", **self.params)
        else:
            base = LogisticRegression(max_iter=2000, class_weight="balanced", **self.params)
        pipeline = Pipeline([("scaler", StandardScaler()), ("clf", base)])
        self.classifier = CalibratedClassifierCV(pipeline, method=self.calibration, cv=self.cv)
        return self.classifier

    def _require_classifier(self) -> CalibratedClassifierCV:
        if self.classifier is None:
            raise RuntimeError("FusionGate has no fitted classifier (neither fit() nor load() was called)")
        return self.classifier

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        if len(np.unique(y)) < 2:
            raise ValueError("FusionGate.fit requires both benign (0) and adversarial (1) examples")
        if self.classifier is None:
            self._build_classifier()
        self._require_classifier().fit(X, y)
        self._fitted = True

    def score(self, X: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("FusionGate must be fit() before scoring")
        return self._require_classifier().predict_proba(X)[:, 1]

    def calibrate_partition_threshold(self, partition: str, X_val: np.ndarray, y_val: np.ndarray, target_fpr: float) -> PartitionThreshold:
        """Finds the score threshold on this partition's validation set that
        achieves the closest FPR <= target_fpr (never exceeding it)."""
        scores = self.score(X_val)
        fpr, tpr, thresh = roc_curve(y_val, scores)
        valid = fpr <= target_fpr
        if not valid.any():
            chosen_idx = int(np.argmin(fpr))
            logger.warning("Partition '%s': no threshold achieves FPR<=%.4f; using best available FPR=%.4f", partition, target_fpr, fpr[chosen_idx])
        else:
            candidate_idxs = np.where(valid)[0]
            chosen_idx = candidate_idxs[np.argmax(tpr[candidate_idxs])]

        # sklearn's roc_curve prepends an infinite threshold (the
        # "classify nothing as positive" operating point). Storing it would
        # produce a gate that can never flag anything, so fall back to just
        # above the highest observed score instead.
        chosen_threshold = float(thresh[chosen_idx])
        if not np.isfinite(chosen_threshold):
            chosen_threshold = float(np.max(scores)) + 1e-9
            logger.warning("Partition '%s': degenerate infinite ROC threshold replaced with %.6f", partition, chosen_threshold)

        result = PartitionThreshold(
            threshold=chosen_threshold, target_fpr=target_fpr,
            achieved_fpr=float(fpr[chosen_idx]), achieved_tpr=float(tpr[chosen_idx]),
        )
        self.thresholds[partition] = result
        logger.info("Partition '%s' calibrated: threshold=%.4f achieved_fpr=%.4f achieved_tpr=%.4f", partition, result.threshold, result.achieved_fpr, result.achieved_tpr)
        return result

    def decide(self, x: np.ndarray, partition: str) -> tuple[bool, float]:
        """Returns (flagged, score) using the partition-specific threshold;
        falls back to a global 0.5 threshold with a warning if that
        partition was never calibrated."""
        score = float(self.score(x.reshape(1, -1))[0])
        if partition in self.thresholds:
            threshold = self.thresholds[partition].threshold
        else:
            logger.warning("No calibrated threshold for partition '%s'; falling back to 0.5", partition)
            threshold = 0.5
        return score >= threshold, score

    def save(self, out_dir: str | Path) -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.classifier, out_dir / "fusion_classifier.joblib")
        with open(out_dir / "thresholds.json", "w", encoding="utf-8") as fh:
            json.dump({k: vars(v) for k, v in self.thresholds.items()}, fh, indent=2)
        with open(out_dir / "metadata.json", "w", encoding="utf-8") as fh:
            json.dump(
                {"model_type": self.model_type, "calibration": self.calibration, "cv": self.cv, "params": self.params},
                fh, indent=2,
            )

    @classmethod
    def load(cls, in_dir: str | Path, model_type: Literal["gbdt", "logistic", "rf"] | None = None, calibration: str | None = None) -> "FusionGate":
        """Reconstructs a saved gate. model_type/calibration are read from the
        saved metadata.json when present, so a caller cannot accidentally
        mislabel a loaded model by passing stale defaults."""
        in_dir = Path(in_dir)
        meta_path = in_dir / "metadata.json"
        meta: dict = {}
        if meta_path.exists():
            with open(meta_path, "r", encoding="utf-8") as fh:
                meta = json.load(fh)

        gate = cls(
            model_type=model_type or meta.get("model_type", "gbdt"),
            calibration=calibration or meta.get("calibration", "sigmoid"),
            cv=int(meta.get("cv", 5)),
            params=meta.get("params"),
        )
        gate.classifier = joblib.load(in_dir / "fusion_classifier.joblib")
        gate._fitted = True
        thresholds_path = in_dir / "thresholds.json"
        if thresholds_path.exists():
            with open(thresholds_path, "r", encoding="utf-8") as fh:
                raw = json.load(fh)
            gate.thresholds = {k: PartitionThreshold(**v) for k, v in raw.items()}
        return gate
