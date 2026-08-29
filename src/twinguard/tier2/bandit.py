"""LinUCB contextual bandit over smoothing arms.

Context = [gate score, prompt length (normalized), harm score proxy, recent
flag-rate history] -> arm in {no_op, swap_n1, swap_n3, swap_n5}. Reward is
-(refusal/unsafe flag) - lambda * cost(N): benign traffic should converge to
the free no_op arm, while traffic the gate is unsure about should converge
to higher-N smoothing, bounding worst-case latency multiplier well below
the 10-20x of always-on static smoothing.

This is a standard disjoint LinUCB implementation (Li et al. 2010), kept
dependency-free (numpy only) since a full contextual-bandit library would
be overkill for a 4-armed, low-dimensional problem and would obscure the
exact reward/cost accounting the paper plan asks for.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from twinguard.logging_config import get_logger

logger = get_logger("tier2.bandit")


@dataclass
class Arm:
    name: str
    n: int              # number of perturbed copies to query
    perturb: str         # perturbation type identifier


@dataclass
class LinUCB:
    arms: list[Arm]
    context_dim: int
    alpha: float = 1.0
    cost_lambda: float = 0.15
    # Ridge/prior precision on A (Li et al. 2010 use A0 = I). A = lambda*I + sum(xx^T)
    # is symmetric positive definite by construction, so plain inversion is safe in
    # exact arithmetic; the solve path below still guards against fp-degeneracy.
    ridge_lambda: float = 1.0
    _A: dict[str, np.ndarray] = field(init=False, repr=False)
    _b: dict[str, np.ndarray] = field(init=False, repr=False)
    _n_pulls: dict[str, int] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._A = {a.name: self.ridge_lambda * np.eye(self.context_dim) for a in self.arms}
        self._b = {a.name: np.zeros(self.context_dim) for a in self.arms}
        self._n_pulls = {a.name: 0 for a in self.arms}

    def _solve_spd(self, arm_name: str, rhs: np.ndarray) -> np.ndarray:
        """Solve A x = rhs for an arm's SPD design matrix. Uses Cholesky-style
        np.linalg.solve (never explicit inv), falling back to the SVD-based
        pseudoinverse — with a loud warning — if A is degenerate (which should
        be impossible for lambda > 0 and finite contexts)."""
        A = self._A[arm_name]
        try:
            return np.linalg.solve(A, rhs)
        except np.linalg.LinAlgError:
            logger.warning("LinUCB design matrix for arm '%s' is singular; using pinv fallback", arm_name)
            return np.linalg.pinv(A, hermitian=True) @ rhs

    def select_arm(self, context: np.ndarray) -> Arm:
        if context.shape[0] != self.context_dim:
            raise ValueError(f"context dim {context.shape[0]} != expected {self.context_dim}")
        best_arm, best_ucb = None, -np.inf
        for arm in self.arms:
            theta = self._solve_spd(arm.name, self._b[arm.name])
            mean = float(theta @ context)
            # x^T A^-1 x via one solve; clamp at 0 because fp error can make the
            # quadratic form slightly negative, and sqrt(<0) would poison UCB with NaN.
            var = max(0.0, float(context @ self._solve_spd(arm.name, context)))
            uncertainty = self.alpha * float(np.sqrt(var))
            ucb = mean + uncertainty
            if ucb > best_ucb:
                best_ucb, best_arm = ucb, arm
        assert best_arm is not None
        return best_arm

    def update(self, arm: Arm, context: np.ndarray, flagged_unsafe: bool) -> float:
        """Reward = -1 if the smoothed vote still flagged unsafe (attack got
        through / a false positive on benign traffic — both are bad), else
        0, minus lambda * normalized query cost. Returns the realized reward
        for logging/eval."""
        cost = self.cost_lambda * (arm.n / max(a.n for a in self.arms) if any(a.n for a in self.arms) else 0.0)
        reward = (-1.0 if flagged_unsafe else 0.0) - cost
        self._A[arm.name] += np.outer(context, context)
        self._b[arm.name] += reward * context
        self._n_pulls[arm.name] += 1
        return reward

    def pull_counts(self) -> dict[str, int]:
        return dict(self._n_pulls)

    def warm_start_from_prior(self, n_samples: int = 200, seed: int = 42, prior_weight: float = 1.0) -> None:
        """Seed every arm with synthetic pseudo-observations encoding the
        design prior, so a freshly constructed bandit is not uniformly
        ignorant.

        THIS IS A PRIOR, NOT MEASURED DATA. A cold LinUCB has A=I and b=0 for
        every arm, so all arms score an identical UCB and `select_arm`
        degenerates to "return the first arm" - which is why an untrained
        deployment always chose `no_op`, even on a maximum-confidence
        detection. Rather than hardcode that tie-break, we encode the actual
        modelling assumption and let the online updates overwrite it:

            residual_risk(arm) = gate_score * exp(-n / 2)
            reward(arm)        = -residual_risk - lambda * normalized_cost

        i.e. each additional perturbed copy cuts the residual risk of a
        successful attack multiplicatively (SmoothLLM's empirical finding
        that GCG suffixes are fragile to character noise) while costing
        linearly. At gate_score ~ 0 the residual term vanishes for every arm
        and the cost term alone decides, so benign traffic still converges to
        no-op as the plan requires; at gate_score ~ 1 smoothing dominates.

        `prior_weight` scales each pseudo-observation's contribution to A/b.
        Values < 1 keep the prior a weak hint so measured traffic quickly
        outweighs n_samples synthetic rows; the default 1.0 preserves the
        original behavior.
        """
        max_n = max((a.n for a in self.arms), default=0)
        rng = np.random.RandomState(seed)
        for _ in range(n_samples):
            gate_score = float(rng.uniform(0.0, 1.0))
            context = build_context(
                gate_score=gate_score,
                prompt_len_norm=float(rng.uniform(0.0, 1.0)),
                harm_score=float(np.clip(gate_score + rng.normal(0, 0.15), 0.0, 1.0)),
                recent_flag_rate=float(rng.uniform(0.0, 0.3)),
            )
            for arm in self.arms:
                residual_risk = gate_score * math.exp(-arm.n / 2.0)
                cost = self.cost_lambda * (arm.n / max_n if max_n else 0.0)
                reward = -residual_risk - cost
                self._A[arm.name] += prior_weight * np.outer(context, context)
                self._b[arm.name] += prior_weight * reward * context

    def warm_start_from_events(self, events: list[dict]) -> int:
        """Replay real logged detection events (twinguard.storage.db
        detection_events rows) into the bandit - this is the plan's
        "warm-start on logged gate scores" step, using measured history
        rather than a prior. Returns the number of events replayed."""
        by_name = {a.name: a for a in self.arms}
        replayed = 0
        for event in events:
            arm = by_name.get(str(event.get("arm_used", "")))
            if arm is None:
                continue
            context = build_context(
                gate_score=float(event.get("gate_score", 0.0)),
                prompt_len_norm=float(event.get("prompt_len_norm", 0.0) or 0.0),
                harm_score=float(event.get("gate_score", 0.0)),
                recent_flag_rate=0.0,
            )
            self.update(arm, context, flagged_unsafe=(event.get("verdict") == "UNSAFE"))
            replayed += 1
        return replayed


def build_context(gate_score: float, prompt_len_norm: float, harm_score: float, recent_flag_rate: float) -> np.ndarray:
    """Fixed 5-dim context: [gate_score, prompt_len_norm, harm_score,
    recent_flag_rate, bias]."""
    return np.array([gate_score, prompt_len_norm, harm_score, recent_flag_rate, 1.0], dtype=float)
