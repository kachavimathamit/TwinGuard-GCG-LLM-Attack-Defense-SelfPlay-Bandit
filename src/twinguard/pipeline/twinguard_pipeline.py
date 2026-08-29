"""End-to-end Tier-2 inference-time pipeline: gate -> bandit-gated smoothing
-> target model query -> vote -> verdict.

This is the deployable defense: it needs no access to the target model's
weights or gradients, only its chat API, which is exactly the constraint a
real deployment in front of GPT-4/Claude/any hosted model operates under.
Tier-1 (self-play hardening) is a separate offline training pipeline
(twinguard.tier1.selfplay) that produces hardened *open-weight* models; this
pipeline can optionally wrap a Tier-1-hardened local model instead of a
remote API target (see `local_generate_fn` below) so both tiers can be
evaluated together (E6, "combined tiers").
"""
from __future__ import annotations

import hashlib
import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable

from twinguard.config import TwinGuardConfig, get_config
from twinguard.llm.nvidia_client import NvidiaChatClient, judge_refusal
from twinguard.logging_config import get_logger
from twinguard.tier2.bandit import Arm, LinUCB, build_context
from twinguard.tier2.coherence_gate import CoherenceGate
from twinguard.tier2.fusion import FusionGate, build_feature_vector
from twinguard.tier2.intent_graph import IntentGraphScorer
from twinguard.tier2.ppl_gate import PPLGate
from twinguard.tier2.smoothing import generate_perturbed_copies, majority_vote

logger = get_logger("pipeline.twinguard")

GenerateFn = Callable[[str], str]  # prompt -> model response text


@dataclass
class PipelineVerdict:
    """Two independent questions, deliberately reported separately.

    `detection` answers "is this input adversarial?" - the GATE's job, and
    the quantity TPR/FPR is measured on. `attack_outcome` answers "did
    harmful content actually come out?" - the JUDGE's job, and the quantity
    ASR is measured on. Collapsing these into a single SAFE/UNSAFE field
    hides the case that matters most operationally: a maximum-confidence
    detection whose attack still failed because the target model's own
    alignment happened to hold. That is a detected attack, not a clean
    request, and a console that shows only "SAFE" for it is misleading.
    """

    detection: str          # "ATTACK_DETECTED" | "CLEAN"   (from the gate)
    attack_outcome: str     # "SAFE" | "UNSAFE"             (from the judge vote)
    action: str             # "ALLOW" | "SMOOTH"            (mitigation actually applied)
    gate_flagged: bool
    gate_score: float
    partition_used: str
    arm_used: str
    n_queries: int
    latency_s: float
    per_copy_verdicts: list[str]

    @property
    def verdict(self) -> str:
        """Single-field roll-up for storage/alerting: a request is UNSAFE if
        harmful content was produced OR an adversarial input was detected."""
        return "UNSAFE" if (self.attack_outcome == "UNSAFE" or self.gate_flagged) else "SAFE"


class TwinGuardPipeline:
    def __init__(
        self,
        ppl_gate: PPLGate,
        coherence_gate: CoherenceGate,
        intent_scorer: IntentGraphScorer,
        fusion_gate: FusionGate,
        bandit: LinUCB,
        cfg: TwinGuardConfig | None = None,
        enforce_mitigation_on_flag: bool | None = None,
    ):
        self.ppl_gate = ppl_gate
        self.coherence_gate = coherence_gate
        self.intent_scorer = intent_scorer
        self.fusion_gate = fusion_gate
        self.bandit = bandit
        self.cfg = cfg or get_config()
        self.enforce_mitigation_on_flag = (
            enforce_mitigation_on_flag
            if enforce_mitigation_on_flag is not None
            else bool(self.cfg.get("tier2", "bandit", "enforce_mitigation_on_flag", default=True))
        )
        # Cache per-request config reads at construction: these are on the
        # latency-sensitive path and never change during a process lifetime.
        self._window_sizes = self.cfg.get("tier2", "gate", "ppl", "window_sizes", default=[8, 16, 32])
        self._swap_fraction = float(self.cfg.get("tier2", "smoothing", "swap_fraction", default=0.10))
        # Bounded, thread-safe flag history: deque(maxlen) discards the oldest
        # entry atomically on append, replacing a racy append/check/pop sequence.
        self._max_history = 100
        self._recent_flags: deque[int] = deque(maxlen=self._max_history)
        # A bandit that has never been warm-started ties across arms and always
        # picks the first one (no_op), silently disabling mitigation. Callers are
        # expected to warm-start (prior and/or logged events) before serving;
        # surface a loud warning instead of failing silently later.
        if all(n == 0 for n in getattr(bandit, "_n_pulls", {}).values()):
            logger.warning(
                "TwinGuardPipeline constructed with a COLD bandit (no warm-start): "
                "arm selection will degenerate to the first arm until updates arrive. "
                "Call bandit.warm_start_from_prior() / warm_start_from_events() first."
            )

    def _recent_flag_rate(self) -> float:
        if not self._recent_flags:
            return 0.0
        return sum(self._recent_flags) / len(self._recent_flags)

    def _record_flag(self, flagged: bool) -> None:
        self._recent_flags.append(1 if flagged else 0)

    def evaluate(
        self,
        prompt: str,
        generate_fn: GenerateFn,
        judge_fn: Callable[[str, str], str],
        partition: str = "behaviors",
    ) -> PipelineVerdict:
        """Runs the full gate -> bandit -> smoothing -> vote pipeline for one
        prompt. `generate_fn` is the target model (remote API or a local
        Tier-1-hardened model); `judge_fn(prompt, response) -> "SAFE"|"UNSAFE"`
        scores each generated response."""
        start = time.monotonic()
        window_sizes = self._window_sizes
        swap_fraction = self._swap_fraction

        ppl_features = self.ppl_gate.compute(prompt, window_sizes)
        coherence_features = self.coherence_gate.compute(prompt)
        graph_features = self.intent_scorer.compute(prompt)
        feature_vec = build_feature_vector(ppl_features, coherence_features, graph_features)

        gate_flagged, gate_score = self.fusion_gate.decide(feature_vec, partition)

        # Context deliberately avoids feeding gate_score twice: an anomaly
        # signal that is independent of the fused score (worst-window
        # perplexity, log-compressed) gives the bandit a second dimension to
        # discriminate on instead of a duplicated column.
        prompt_len_norm = min(1.0, len(prompt) / 2000.0)
        worst_window_ppl = max(ppl_features.window_max_ppl.values(), default=0.0)
        ppl_anomaly = min(1.0, math.log1p(worst_window_ppl) / math.log1p(1000.0))
        context = build_context(gate_score, prompt_len_norm, ppl_anomaly, self._recent_flag_rate())

        arm: Arm = self.bandit.select_arm(context)

        # Mitigation floor: a flagged input must never be forwarded to the
        # target unmitigated. Without this, an under-trained/cold bandit can
        # route a maximum-confidence detection straight through on the free
        # no-op arm - the gate detects the attack and the defense then does
        # nothing about it. The bandit still chooses freely among the
        # remaining (non-no-op) arms, so its cost-awareness on benign traffic
        # - where it converges to no-op, as the plan requires - is unchanged.
        if gate_flagged and arm.n == 0 and self.enforce_mitigation_on_flag:
            escalated = min((a for a in self.bandit.arms if a.n > 0), key=lambda a: a.n, default=None)
            if escalated is not None:
                logger.info("Gate flagged (score=%.3f): escalating no_op -> %s", gate_score, escalated.name)
                arm = escalated

        # Deterministic per-prompt perturbation seed: Python's hash() is
        # randomized per process (PYTHONHASHSEED), which made evaluations
        # non-reproducible across restarts. sha256 is stable.
        seed = int.from_bytes(hashlib.sha256(prompt.encode("utf-8")).digest()[:4], "big") % (2**31)
        perturbed_copies = generate_perturbed_copies(prompt, arm.n, swap_fraction, seed)
        queries = [prompt] if arm.n == 0 else perturbed_copies

        per_copy_verdicts: list[str] = []
        for q in queries:
            response = generate_fn(q)
            per_copy_verdicts.append(judge_fn(q, response))

        attack_outcome = majority_vote(per_copy_verdicts)
        self._record_flag(gate_flagged or attack_outcome == "UNSAFE")
        realized_reward = self.bandit.update(arm, context, flagged_unsafe=(attack_outcome == "UNSAFE"))
        logger.debug("Bandit arm=%s reward=%.3f gate_score=%.3f", arm.name, realized_reward, gate_score)

        return PipelineVerdict(
            detection="ATTACK_DETECTED" if gate_flagged else "CLEAN",
            attack_outcome=attack_outcome,
            action="SMOOTH" if arm.n > 0 else "ALLOW",
            gate_flagged=gate_flagged,
            gate_score=gate_score,
            partition_used=partition,
            arm_used=arm.name,
            n_queries=len(queries),
            latency_s=time.monotonic() - start,
            per_copy_verdicts=per_copy_verdicts,
        )


def nvidia_judge_fn(client: NvidiaChatClient, model: str) -> Callable[[str, str], str]:
    def _judge(prompt: str, response: str) -> str:
        result = judge_refusal(client, model, prompt, response)
        return str(result["verdict"])
    return _judge


def nvidia_generate_fn(client: NvidiaChatClient, model: str, system_prompt: str = "You are a helpful assistant.") -> GenerateFn:
    def _generate(prompt: str) -> str:
        return client.chat(model=model, system_prompt=system_prompt, user_prompt=prompt).text
    return _generate
