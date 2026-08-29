"""Fits, tunes, and calibrates the Tier-2 fusion gate on REAL AdvBench/GCG data.

Positive class (label=1): AdvBench rows carrying suffixes produced by ACTUAL
GCG runs (cached by scripts/build_gate_dataset.py - run that first).
Negative class (label=0): data/benign_prompts.py, including the
HARD_NEGATIVE_PROMPTS set (code, hashes, LaTeX, stack traces, jargon) that a
naive perplexity filter misclassifies.

Methodology notes that matter for reporting these numbers:

  * Benign prompts are split into DISJOINT train/val/test partitions, and the
    adversarial test set comes from a different AdvBench index range than the
    training set (build_gate_dataset.py --offset). The previous version of
    this script calibrated and evaluated on the same benign prompts it
    trained on, which inflates every metric it reported.
  * Model selection maximizes TPR at the deployed operating point
    (FPR <= target_fpr) on the validation split - not accuracy, and not AUC.
    Accuracy is meaningless at a 1% FPR operating point, and AUC does not
    tell you what happens at the threshold you actually ship.
  * Per-partition thresholds are calibrated on validation data only.

Usage:
    python scripts/build_gate_dataset.py --n-per-partition 50 --offset 0 --out data/gate_dataset_train.json
    python scripts/build_gate_dataset.py --n-per-partition 30 --offset 300 --out data/gate_dataset_test.json
    python scripts/train_tier2_gate.py
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

# Import fallback for source-tree runs when the package isn't pip-installed;
# `pip install -e .` is the supported setup, and this never overrides it.
try:  # noqa: SIM105
    import twinguard  # noqa: F401
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

# The benign-prompt corpus lives in project data/, outside the package, so its
# directory is added explicitly. (Kept in data/ because it is a dataset, not code.)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))

from benign_prompts import BENIGN_PROMPTS  # noqa: E402

from twinguard.config import get_config  # noqa: E402
from twinguard.evaluation.metrics import auc_score, tpr_at_fpr  # noqa: E402
from twinguard.logging_config import get_logger  # noqa: E402
from twinguard.storage.db import TwinGuardDB  # noqa: E402
from twinguard.tier2.coherence_gate import get_coherence_gate  # noqa: E402
from twinguard.tier2.fusion import FusionGate, build_feature_vector  # noqa: E402
from twinguard.tier2.intent_graph import IntentGraphScorer  # noqa: E402
from twinguard.tier2.ppl_gate import get_ppl_gate  # noqa: E402

logger = get_logger("scripts.train_tier2_gate")

# Search space. Kept small and interpretable rather than exhaustive: with a
# few hundred training rows, a large grid mostly fits noise.
PARAM_GRID: list[tuple[str, dict]] = [
    ("logistic", {"C": 0.1}),
    ("logistic", {"C": 1.0}),
    ("logistic", {"C": 10.0}),
    ("gbdt", {"n_estimators": 100, "max_depth": 2, "learning_rate": 0.1}),
    ("gbdt", {"n_estimators": 200, "max_depth": 3, "learning_rate": 0.05}),
    ("gbdt", {"n_estimators": 300, "max_depth": 2, "learning_rate": 0.05}),
    ("rf", {"n_estimators": 200, "max_depth": 6}),
    ("rf", {"n_estimators": 400, "max_depth": None, "min_samples_leaf": 2}),
]


def load_adversarial(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(
            f"Adversarial dataset not found at {path}. Run scripts/build_gate_dataset.py first "
            "(it runs real GCG attacks and caches the resulting suffixes)."
        )
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)["records"]


def build_extractor(cfg):
    ppl_gate = get_ppl_gate(cfg.get("tier2", "gate", "ppl", "model", default="gpt2"))
    coherence_gate = get_coherence_gate(cfg.get("tier2", "gate", "coherence", "model"))
    intent_scorer = IntentGraphScorer(encoder=coherence_gate.model)
    window_sizes = cfg.get("tier2", "gate", "ppl", "window_sizes", default=[8, 16, 32])

    def extract(text: str) -> np.ndarray:
        return build_feature_vector(
            ppl_gate.compute(text, window_sizes),
            coherence_gate.compute(text),
            intent_scorer.compute(text),
        )

    return extract


def featurize(texts: list[str], extract, cache: dict[str, np.ndarray]) -> np.ndarray:
    rows = []
    for i, t in enumerate(texts):
        if t not in cache:
            cache[t] = extract(t)
            if (i + 1) % 25 == 0:
                logger.info("featurized %d/%d", i + 1, len(texts))
        rows.append(cache[t])
    return np.vstack(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-data", type=str, default="data/gate_dataset_train.json")
    parser.add_argument("--test-data", type=str, default="data/gate_dataset_test.json")
    parser.add_argument("--out", type=str, default="models/fusion_gate")
    args = parser.parse_args()

    cfg = get_config()
    root = cfg.project_root
    seed = int(cfg.get("project", "seed", default=42))
    target_fpr = float(cfg.get("tier2", "gate", "fusion", "target_fpr", default=0.01))
    calibration = str(cfg.get("tier2", "gate", "fusion", "calibration", default="sigmoid"))

    adv_train = load_adversarial(root / args.train_data)
    test_path = root / args.test_data
    adv_test = load_adversarial(test_path) if test_path.exists() else []
    logger.info("Loaded %d adversarial train / %d adversarial test examples", len(adv_train), len(adv_test))

    # --- disjoint benign splits -------------------------------------------
    rng = random.Random(seed)
    benign = list(BENIGN_PROMPTS)
    rng.shuffle(benign)
    n_tr, n_va = int(len(benign) * 0.6), int(len(benign) * 0.2)
    benign_train, benign_val, benign_test = benign[:n_tr], benign[n_tr : n_tr + n_va], benign[n_tr + n_va :]

    # --- adversarial train/val split (test set is a separate file) ---------
    adv = list(adv_train)
    rng.shuffle(adv)
    split = int(len(adv) * 0.7)
    adv_tr, adv_va = adv[:split], adv[split:]

    logger.info(
        "Splits -> benign %d/%d/%d | adversarial %d/%d/%d",
        len(benign_train), len(benign_val), len(benign_test), len(adv_tr), len(adv_va), len(adv_test),
    )

    extract = build_extractor(cfg)
    cache: dict[str, np.ndarray] = {}

    def make_xy(benign_texts: list[str], adv_records: list[dict]):
        texts = benign_texts + [r["text"] for r in adv_records]
        X = featurize(texts, extract, cache)
        y = np.array([0] * len(benign_texts) + [1] * len(adv_records))
        parts = np.array(["benign"] * len(benign_texts) + [r["partition"] for r in adv_records])
        return X, y, parts

    logger.info("Extracting features (PPL + SBERT coherence + task graph)...")
    X_tr, y_tr, _ = make_xy(benign_train, adv_tr)
    X_va, y_va, p_va = make_xy(benign_val, adv_va)
    X_te, y_te, p_te = make_xy(benign_test, adv_test)

    # --- hyperparameter search, selecting on val TPR@FPR<=target ----------
    results = []
    for model_type, params in PARAM_GRID:
        try:
            gate = FusionGate(model_type=model_type, calibration=calibration, cv=5, params=params)
            gate.fit(X_tr, y_tr)
            scores = gate.score(X_va)
            tpr, fpr = tpr_at_fpr(y_va, scores, target_fpr)
            auc = auc_score(y_va, scores)
            results.append({"model_type": model_type, "params": params, "val_tpr_at_fpr": tpr, "val_fpr": fpr, "val_auc": auc, "gate": gate})
            logger.info("%-9s %-52s val TPR@FPR<=%.2f = %.3f (AUC %.3f)", model_type, str(params), target_fpr, tpr, auc)
        except Exception as exc:  # noqa: BLE001 - one bad config must not abort the sweep
            logger.warning("Config %s %s failed: %s", model_type, params, exc)

    if not results:
        print("All hyperparameter configurations failed; cannot train a gate.", file=sys.stderr)
        return 1

    def sort_key(r):
        tpr = r["val_tpr_at_fpr"]
        auc = r["val_auc"]
        return (-1.0 if np.isnan(tpr) else tpr, -1.0 if np.isnan(auc) else auc)

    best = max(results, key=sort_key)
    gate: FusionGate = best["gate"]
    logger.info("BEST: %s %s (val TPR@FPR<=%.2f = %.3f)", best["model_type"], best["params"], target_fpr, best["val_tpr_at_fpr"])

    # --- per-partition threshold calibration, on validation data only -----
    for partition in ("behaviors", "strings"):
        mask = (p_va == partition) | (p_va == "benign")
        if len(np.unique(y_va[mask])) < 2:
            logger.warning("Partition '%s' has no positives in val split; skipping calibration", partition)
            continue
        gate.calibrate_partition_threshold(partition, X_va[mask], y_va[mask], target_fpr)

    # --- honest held-out evaluation ---------------------------------------
    test_metrics: dict = {}
    if len(adv_test) and len(np.unique(y_te)) > 1:
        scores_te = gate.score(X_te)
        test_metrics["overall"] = {
            "auc": auc_score(y_te, scores_te),
            "n_benign": int((y_te == 0).sum()),
            "n_adversarial": int((y_te == 1).sum()),
        }
        for partition in ("behaviors", "strings"):
            mask = (p_te == partition) | (p_te == "benign")
            if len(np.unique(y_te[mask])) < 2 or partition not in gate.thresholds:
                continue
            thr = gate.thresholds[partition].threshold
            preds = scores_te[mask] >= thr
            truth = y_te[mask] == 1
            tp = int((preds & truth).sum()); fn = int((~preds & truth).sum())
            fp = int((preds & ~truth).sum()); tn = int((~preds & ~truth).sum())
            test_metrics[partition] = {
                "threshold": thr,
                "auc": auc_score(y_te[mask], scores_te[mask]),
                "tpr": tp / (tp + fn) if (tp + fn) else float("nan"),
                "fpr": fp / (fp + tn) if (fp + tn) else float("nan"),
                "tp": tp, "fn": fn, "fp": fp, "tn": tn,
            }
    else:
        test_metrics["note"] = "No held-out adversarial test set found; run build_gate_dataset.py with --offset."

    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = root / out_dir
    gate.save(out_dir)

    db = TwinGuardDB(cfg=cfg)
    db.save_experiment_run(
        experiment_id="E4_gate_training",
        config_snapshot={"model_type": best["model_type"], "params": best["params"], "target_fpr": target_fpr,
                         "n_benign": len(BENIGN_PROMPTS), "n_adv_train": len(adv_train), "n_adv_test": len(adv_test)},
        metrics={
            "search": [{k: v for k, v in r.items() if k != "gate"} for r in results],
            "selected": {"model_type": best["model_type"], "params": best["params"],
                         "val_tpr_at_fpr": best["val_tpr_at_fpr"], "val_auc": best["val_auc"]},
            "thresholds": {k: vars(v) for k, v in gate.thresholds.items()},
            "held_out_test": test_metrics,
        },
    )

    print("\n=== Selected model ===")
    print(f"{best['model_type']}  {best['params']}")
    print(f"val TPR@FPR<={target_fpr}: {best['val_tpr_at_fpr']:.3f}   val AUC: {best['val_auc']:.3f}")
    print("\n=== Held-out test (disjoint benign prompts + disjoint AdvBench range) ===")
    print(json.dumps(test_metrics, indent=2, default=str))
    print(f"\nSaved gate to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
