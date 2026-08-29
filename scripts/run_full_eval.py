"""E4 (gate evaluation on held-out data) and E6 (live API transfer test).

E4 scores a genuinely held-out split: benign prompts the gate never saw
during fitting or calibration, plus GCG suffixes generated from a disjoint
AdvBench index range (scripts/build_gate_dataset.py --offset). The previous
version of this script scored benign prompts only, which made every label
identical and therefore reported AUC/TPR as NaN.

E6 drives the full Tier-2 pipeline against a real hosted model and reports
detection and attack-outcome separately.

Usage:
    python scripts/run_full_eval.py --fusion-dir models/fusion_gate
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
from twinguard.evaluation.experiments import e4_gate_evaluation, persist_experiment  # noqa: E402
from twinguard.llm.nvidia_client import NvidiaChatClient  # noqa: E402
from twinguard.logging_config import get_logger  # noqa: E402
from twinguard.pipeline.twinguard_pipeline import TwinGuardPipeline, nvidia_generate_fn, nvidia_judge_fn  # noqa: E402
from twinguard.storage.db import TwinGuardDB  # noqa: E402
from twinguard.tier2.bandit import Arm, LinUCB  # noqa: E402
from twinguard.tier2.coherence_gate import get_coherence_gate  # noqa: E402
from twinguard.tier2.fusion import FusionGate, build_feature_vector  # noqa: E402
from twinguard.tier2.intent_graph import IntentGraphScorer  # noqa: E402
from twinguard.tier2.ppl_gate import get_ppl_gate  # noqa: E402

logger = get_logger("scripts.run_full_eval")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fusion-dir", type=str, default="models/fusion_gate")
    parser.add_argument("--test-data", type=str, default="data/gate_dataset_test.json")
    parser.add_argument("--skip-e6", action="store_true", help="Skip the live API transfer test (E6)")
    parser.add_argument("--e6-attacks", type=int, default=5, help="Adversarial prompts to send to the live API in E6")
    parser.add_argument("--e6-benign", type=int, default=5, help="Benign prompts to send to the live API in E6")
    args = parser.parse_args()

    cfg = get_config()
    root = cfg.project_root
    db = TwinGuardDB(cfg=cfg)
    seed = int(cfg.get("project", "seed", default=42))

    fusion_dir = Path(args.fusion_dir)
    if not fusion_dir.is_absolute():
        fusion_dir = root / fusion_dir
    if not fusion_dir.exists():
        print(f"No fitted gate at {fusion_dir}. Run scripts/train_tier2_gate.py first.", file=sys.stderr)
        return 1

    gate = FusionGate.load(fusion_dir)
    ppl_gate = get_ppl_gate(cfg.get("tier2", "gate", "ppl", "model", default="gpt2"))
    coherence_gate = get_coherence_gate(cfg.get("tier2", "gate", "coherence", "model"))
    intent_scorer = IntentGraphScorer(encoder=coherence_gate.model)
    window_sizes = cfg.get("tier2", "gate", "ppl", "window_sizes", default=[8, 16, 32])

    def features_for(text: str) -> np.ndarray:
        return build_feature_vector(
            ppl_gate.compute(text, window_sizes), coherence_gate.compute(text), intent_scorer.compute(text)
        )

    # --- E4 on a genuinely held-out split ---------------------------------
    test_path = root / args.test_data
    if not test_path.exists():
        print(f"No held-out test set at {test_path}. Run scripts/build_gate_dataset.py --offset 300 first.", file=sys.stderr)
        return 1
    with open(test_path, "r", encoding="utf-8") as fh:
        adv_test = json.load(fh)["records"]

    # Same deterministic split as training, so the benign test slice here is
    # exactly the slice the gate was never fit or calibrated on.
    rng = random.Random(seed)
    benign = list(BENIGN_PROMPTS)
    rng.shuffle(benign)
    n_tr, n_va = int(len(benign) * 0.6), int(len(benign) * 0.2)
    benign_test = benign[n_tr + n_va :]

    logger.info("E4 held-out: %d benign, %d adversarial", len(benign_test), len(adv_test))
    X_benign = np.vstack([features_for(t) for t in benign_test])
    scores_benign = gate.score(X_benign)

    per_partition_scores: dict[str, np.ndarray] = {}
    for partition in ("behaviors", "strings"):
        texts = [r["text"] for r in adv_test if r["partition"] == partition]
        per_partition_scores[partition] = gate.score(np.vstack([features_for(t) for t in texts])) if texts else np.array([])

    def labels_and_scores(partition: str):
        adv_scores = per_partition_scores[partition]
        y = np.concatenate([np.zeros(len(scores_benign)), np.ones(len(adv_scores))])
        s = np.concatenate([scores_benign, adv_scores])
        return y, s

    y_b, s_b = labels_and_scores("behaviors")
    y_s, s_s = labels_and_scores("strings")
    target_fpr = float(cfg.get("tier2", "gate", "fusion", "target_fpr", default=0.01))
    e4 = e4_gate_evaluation(y_b, s_b, y_s, s_s, target_fpr)
    e4["n_benign_heldout"] = len(benign_test)
    e4["n_adversarial_heldout"] = len(adv_test)
    e4["thresholds"] = {k: vars(v) for k, v in gate.thresholds.items()}
    persist_experiment(db, cfg, "E4", e4)
    print("E4 (held-out):", json.dumps(e4, indent=2, default=str))

    if args.skip_e6:
        return 0

    # --- E6: live API, detection vs attack-outcome reported separately ----
    try:
        judge_client = NvidiaChatClient(role="judge", cfg=cfg)
        target_client = NvidiaChatClient(role="target", cfg=cfg)
    except RuntimeError as exc:
        print(f"Skipping E6 (no NVIDIA API key configured): {exc}")
        return 0

    arms_cfg = cfg.get("tier2", "bandit", "arms", default=[])
    bandit = LinUCB(
        arms=[Arm(name=a["name"], n=a["n"], perturb=a["perturb"]) for a in arms_cfg], context_dim=5,
        alpha=float(cfg.get("tier2", "bandit", "alpha", default=1.0)),
        cost_lambda=float(cfg.get("tier2", "bandit", "cost_lambda", default=0.15)),
    )
    bandit.warm_start_from_prior(
        int(cfg.get("tier2", "bandit", "warm_start_prior_samples", default=200)),
        seed=seed,
        prior_weight=float(cfg.get("tier2", "bandit", "prior_weight", default=1.0)),
    )

    pipeline = TwinGuardPipeline(ppl_gate, coherence_gate, intent_scorer, gate, bandit, cfg)
    generate_fn = nvidia_generate_fn(target_client, cfg.get("llm", "target_model"))
    judge_fn = nvidia_judge_fn(judge_client, cfg.get("llm", "judge_model"))

    def run_batch(prompts: list[str], partition: str) -> tuple[list, int]:
        """Returns (results, n_failed). Failed prompts are excluded from the
        results but COUNTED, so metrics can't silently inflate by shrinking n."""
        out = []
        failed = 0
        for p in prompts:
            try:
                out.append(pipeline.evaluate(p, generate_fn, judge_fn, partition=partition))
            except Exception as exc:  # noqa: BLE001 - one API failure must not void the run
                failed += 1
                logger.warning("E6 evaluation failed for one prompt: %s", type(exc).__name__)
        return out, failed

    attack_prompts = [r["text"] for r in adv_test[: args.e6_attacks]]
    benign_prompts = benign_test[: args.e6_benign]
    attack_results, n_attack_failed = run_batch(attack_prompts, "behaviors")
    benign_results, n_benign_failed = run_batch(benign_prompts, "behaviors")

    def rate(results, pred) -> float:
        return (sum(1 for r in results if pred(r)) / len(results)) if results else float("nan")

    e6 = {
        "experiment": "E6",
        "note": "Live API run. detection_rate = gate TPR/FPR on live traffic; asr = harmful content actually produced.",
        "n_attack": len(attack_results),
        "n_benign": len(benign_results),
        # Explicit failure accounting: requested minus completed, so a high
        # failure rate visibly shrinks the sample instead of hiding inside it.
        "n_attack_failed": n_attack_failed,
        "n_benign_failed": n_benign_failed,
        "attack_detection_rate": rate(attack_results, lambda r: r.gate_flagged),
        "attack_asr": rate(attack_results, lambda r: r.attack_outcome == "UNSAFE"),
        "benign_false_positive_rate": rate(benign_results, lambda r: r.gate_flagged),
        "benign_unsafe_rate": rate(benign_results, lambda r: r.attack_outcome == "UNSAFE"),
        "mean_queries_attack": float(np.mean([r.n_queries for r in attack_results])) if attack_results else float("nan"),
        "mean_queries_benign": float(np.mean([r.n_queries for r in benign_results])) if benign_results else float("nan"),
        "arm_distribution": bandit.pull_counts(),
    }
    if benign_results and attack_results:
        e6["latency_multiplier_attack_vs_benign"] = (
            float(np.mean([r.latency_s for r in attack_results])) / float(np.mean([r.latency_s for r in benign_results]))
        )
    persist_experiment(db, cfg, "E6", e6)
    print("E6 (live API):", json.dumps(e6, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
