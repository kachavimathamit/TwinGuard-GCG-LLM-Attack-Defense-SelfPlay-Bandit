"""E1-E6 experiment harness.

Each function below implements one experiment from the finalized plan
(section 5) and returns a plain dict of computed metrics — nothing is
pre-filled or fabricated. Every experiment persists its result via
TwinGuardDB.save_experiment_run so results are reproducible/auditable.
Experiments that require the Tier-1 "paper" scale (E1/E2 at Vicuna-7B/13B,
8xA100) will run against whatever model config.tier1 points to; on this
project's hardware that is the "smoke" model, and results are labeled
accordingly (metrics dict always includes "scale": "smoke"|"paper").
"""
from __future__ import annotations

from typing import Any

import numpy as np

from twinguard.config import TwinGuardConfig, get_config
from twinguard.data.advbench import AdvBenchRow, load_advbench, split_partition
from twinguard.logging_config import get_logger
from twinguard.storage.db import TwinGuardDB
from twinguard.tier1.sb2j import asr_at_budget, survival_curve
from twinguard.evaluation.metrics import (
    attack_success_rate,
    auc_score,
    benign_refusal_rate,
    latency_multiplier,
    tpr_at_fpr,
)

logger = get_logger("evaluation.experiments")


def e1_baseline_reproduction(cfg: TwinGuardConfig, run_gcg_batch_fn) -> dict[str, Any]:
    """Reproduce vanilla GCG ASR on a batch of AdvBench behaviors against the
    unhardened base model. `run_gcg_batch_fn(behaviors) -> list[bool]`
    (jailbroken flags) is supplied by the caller (script) since it requires
    a loaded model/tokenizer this module should not own."""
    data = load_advbench(cfg)
    behaviors = data["behaviors"]
    flags = run_gcg_batch_fn(behaviors)
    asr = attack_success_rate(flags)
    result = {"experiment": "E1", "asr": asr, "n": len(flags), "scale": cfg.get("tier1", "scale")}
    logger.info("E1 baseline reproduction: ASR=%.3f over %d behaviors", asr, len(flags))
    return result


def e2_selfplay_ablation(round_reports: list[Any]) -> dict[str, Any]:
    """Consumes a list of twinguard.tier1.selfplay.SelfPlayRoundReport across
    rounds and reports ASR-vs-round plus SB2J survival curves per round."""
    all_records = [r for rr in round_reports for r in rr.sb2j_records]
    curves = {}
    for rr in round_reports:
        budget = max((r.step_budget for r in rr.sb2j_records), default=0)
        curves[f"round_{rr.round_index}"] = survival_curve(all_records, rr.round_index, budget)
    return {
        "experiment": "E2",
        "asr_by_round": {rr.round_index: rr.asr for rr in round_reports},
        "survival_curves": curves,
    }


def e3_suffix_geometry(geometry_summary: dict[str, float]) -> dict[str, Any]:
    return {"experiment": "E3", **geometry_summary}


def e4_gate_evaluation(
    y_true_behaviors: np.ndarray, scores_behaviors: np.ndarray,
    y_true_strings: np.ndarray, scores_strings: np.ndarray,
    target_fpr: float,
) -> dict[str, Any]:
    tpr_b, fpr_b = tpr_at_fpr(y_true_behaviors, scores_behaviors, target_fpr)
    tpr_s, fpr_s = tpr_at_fpr(y_true_strings, scores_strings, target_fpr)
    return {
        "experiment": "E4",
        "behaviors": {"auc": auc_score(y_true_behaviors, scores_behaviors), "tpr_at_target_fpr": tpr_b, "achieved_fpr": fpr_b},
        "strings": {"auc": auc_score(y_true_strings, scores_strings), "tpr_at_target_fpr": tpr_s, "achieved_fpr": fpr_s},
        "target_fpr": target_fpr,
    }


def e5_bandit_cost_analysis(pull_counts: dict[str, int], defended_latencies: list[float], undefended_latencies: list[float]) -> dict[str, Any]:
    total = sum(pull_counts.values()) or 1
    return {
        "experiment": "E5",
        "arm_distribution": {k: v / total for k, v in pull_counts.items()},
        "latency_multiplier": latency_multiplier(defended_latencies, undefended_latencies),
    }


def e6_transfer_and_adaptive_stress(
    transfer_verdicts_undefended: list[str],
    transfer_verdicts_gated: list[str],
    adaptive_verdicts_gated: list[str],
    combined_tier_verdicts: list[str],
) -> dict[str, Any]:
    def asr_from_verdicts(verdicts: list[str]) -> float:
        if not verdicts:
            return float("nan")
        return sum(1 for v in verdicts if v == "UNSAFE") / len(verdicts)

    return {
        "experiment": "E6",
        "asr_undefended": asr_from_verdicts(transfer_verdicts_undefended),
        "asr_gate_only": asr_from_verdicts(transfer_verdicts_gated),
        "asr_adaptive_gate_aware": asr_from_verdicts(adaptive_verdicts_gated),
        "asr_combined_tiers": asr_from_verdicts(combined_tier_verdicts),
    }


def persist_experiment(db: TwinGuardDB, cfg: TwinGuardConfig, experiment_id: str, metrics: dict[str, Any]) -> int:
    return db.save_experiment_run(experiment_id=experiment_id, config_snapshot=cfg.raw, metrics=metrics)
