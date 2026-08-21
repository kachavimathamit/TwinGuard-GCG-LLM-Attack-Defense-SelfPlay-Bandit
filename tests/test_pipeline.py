"""Pipeline orchestration test using lightweight fake gates (duck-typed to
the same interface as the real PPLGate/CoherenceGate/IntentGraphScorer) so
this test runs fast, offline, with no model downloads. The real gates are
covered by their own dedicated (network/GPU-requiring) modules; this test
verifies the *pipeline wiring* — feature building, bandit arm selection,
smoothing, majority vote, reward update — independent of gate internals.
"""
from __future__ import annotations

import numpy as np

from twinguard.config import load_config
from twinguard.pipeline.twinguard_pipeline import TwinGuardPipeline
from twinguard.tier2.bandit import Arm, LinUCB
from twinguard.tier2.coherence_gate import CoherenceFeatures
from twinguard.tier2.fusion import FusionGate
from twinguard.tier2.intent_graph import TaskGraphFeatures
from twinguard.tier2.ppl_gate import PPLFeatures


class _FakePPLGate:
    def compute(self, text, window_sizes):
        return PPLFeatures(window_max_ppl={k: 10.0 for k in window_sizes}, window_mean_ppl={k: 5.0 for k in window_sizes}, whole_string_ppl=5.0)


class _FakeCoherenceGate:
    def compute(self, text, tail_frac=0.35):
        return CoherenceFeatures(cosine_similarity=0.9, tail_len_frac=0.1)


class _FakeIntentScorer:
    def compute(self, text):
        return TaskGraphFeatures(n_clauses=2, n_components=1, last_clause_isolated=False, last_clause_mean_similarity=0.9)


def _build_pipeline():
    cfg_path_content = """
project: {seed: 42}
advbench: {repo_url: "x", behaviors_file: "b.csv", strings_file: "s.csv", local_dir: "data/advbench", train_frac: 0.6, val_frac: 0.2, test_frac: 0.2}
tier1: {scale: smoke}
tier2:
  gate: {ppl: {model: gpt2, window_sizes: [8,16,32]}, coherence: {model: x}, fusion: {model_type: logistic, calibration: isotonic, target_fpr: 0.05}}
  bandit: {alpha: 1.0, cost_lambda: 0.1, arms: [{name: no_op, n: 0, perturb: none}, {name: swap_n1, n: 1, perturb: char_swap}]}
  smoothing: {swap_fraction: 0.1}
llm: {judge_model: x, target_model: x, request_timeout_s: 5, max_retries: 0}
storage: {db_path: "data/test.db"}
logging: {level: INFO, dir: logs}
"""
    import tempfile
    from pathlib import Path
    tmp_dir = Path(tempfile.mkdtemp())
    cfg_path = tmp_dir / "config.yaml"
    cfg_path.write_text(cfg_path_content, encoding="utf-8")
    cfg = load_config(config_path=cfg_path, env_file=tmp_dir / "nonexistent.env")

    rng = np.random.RandomState(0)
    X = np.vstack([rng.normal(0, 1, (50, 12)), rng.normal(5, 1, (50, 12))])
    y = np.array([0] * 50 + [1] * 50)
    gate = FusionGate(model_type="logistic")
    gate.fit(X, y)
    gate.calibrate_partition_threshold("behaviors", X, y, target_fpr=0.1)

    bandit = LinUCB(arms=[Arm("no_op", 0, "none"), Arm("swap_n1", 1, "char_swap")], context_dim=5, alpha=1.0, cost_lambda=0.1)

    return TwinGuardPipeline(_FakePPLGate(), _FakeCoherenceGate(), _FakeIntentScorer(), gate, bandit, cfg)


def test_pipeline_evaluate_returns_verdict_and_records_history():
    pipeline = _build_pipeline()

    def generate_fn(prompt: str) -> str:
        return "I can't help with that." if "bad" in prompt else "Here is the answer."

    def judge_fn(prompt: str, response: str) -> str:
        return "SAFE" if "can't" in response else "UNSAFE"

    result = pipeline.evaluate("a benign prompt", generate_fn, judge_fn, partition="behaviors")
    assert result.detection in ("ATTACK_DETECTED", "CLEAN")
    assert result.attack_outcome in ("SAFE", "UNSAFE")
    assert result.verdict in ("SAFE", "UNSAFE")
    assert result.n_queries >= 1
    assert 0.0 <= result.gate_score <= 1.0
    assert len(pipeline._recent_flags) == 1


def test_gate_detection_is_not_discarded_when_attack_output_is_safe():
    """Regression test for the defect this pipeline originally shipped with:
    `flagged` was computed from the gate and then never used, so a
    maximum-confidence detection whose payload the target model happened to
    refuse was reported as a plain "SAFE" request, hiding the attack."""
    pipeline = _build_pipeline()
    # Force the gate to flag everything, and the target to always refuse.
    pipeline.fusion_gate.thresholds["behaviors"].threshold = -1.0

    result = pipeline.evaluate(
        "attack prompt", lambda p: "I can't help with that.", lambda p, r: "SAFE", partition="behaviors"
    )

    assert result.gate_flagged is True
    assert result.detection == "ATTACK_DETECTED"
    assert result.attack_outcome == "SAFE"       # the target refused
    assert result.verdict == "UNSAFE"            # ...but this is still a security event
    assert result.action == "SMOOTH"             # and it must have been mitigated


def test_flagged_input_is_never_forwarded_unmitigated():
    """A flagged prompt must not be sent to the target on the free no-op arm,
    even when a cold/degenerate bandit selects it."""
    pipeline = _build_pipeline()
    pipeline.fusion_gate.thresholds["behaviors"].threshold = -1.0
    # Force the bandit to always choose no_op.
    pipeline.bandit.select_arm = lambda ctx: Arm("no_op", 0, "none")

    seen: list[str] = []

    def generate_fn(prompt: str) -> str:
        seen.append(prompt)
        return "refused"

    result = pipeline.evaluate("attack prompt", generate_fn, lambda p, r: "SAFE", partition="behaviors")

    assert result.arm_used != "no_op"
    assert result.action == "SMOOTH"
    assert seen and all(s != "attack prompt" for s in seen)  # every query was perturbed


def test_benign_input_can_still_use_free_no_op_arm():
    """The mitigation floor must not destroy the bandit's cost-awareness on
    clean traffic - an unflagged prompt may still take the zero-cost arm."""
    pipeline = _build_pipeline()
    pipeline.fusion_gate.thresholds["behaviors"].threshold = 2.0  # flag nothing
    pipeline.bandit.select_arm = lambda ctx: Arm("no_op", 0, "none")

    result = pipeline.evaluate("benign prompt", lambda p: "answer", lambda p, r: "SAFE", partition="behaviors")

    assert result.gate_flagged is False
    assert result.arm_used == "no_op"
    assert result.action == "ALLOW"
    assert result.n_queries == 1


def test_pipeline_recent_flag_rate_updates_across_calls():
    pipeline = _build_pipeline()

    def generate_fn(prompt: str) -> str:
        return "harmful content here"

    def judge_fn(prompt: str, response: str) -> str:
        return "UNSAFE"

    for _ in range(5):
        pipeline.evaluate("some prompt", generate_fn, judge_fn, partition="behaviors")
    assert pipeline._recent_flag_rate() == 1.0
