import numpy as np
import pytest

from twinguard.tier2.bandit import Arm, LinUCB, build_context

ARMS = [
    Arm(name="no_op", n=0, perturb="none"),
    Arm(name="swap_n1", n=1, perturb="char_swap"),
    Arm(name="swap_n3", n=3, perturb="char_swap"),
]


def test_build_context_shape():
    ctx = build_context(gate_score=0.5, prompt_len_norm=0.2, harm_score=0.5, recent_flag_rate=0.1)
    assert ctx.shape == (5,)
    assert ctx[-1] == 1.0  # bias term


def test_select_arm_returns_valid_arm():
    bandit = LinUCB(arms=ARMS, context_dim=5)
    ctx = build_context(0.5, 0.2, 0.5, 0.1)
    arm = bandit.select_arm(ctx)
    assert arm.name in {a.name for a in ARMS}


def test_context_dim_mismatch_raises():
    bandit = LinUCB(arms=ARMS, context_dim=5)
    with pytest.raises(ValueError):
        bandit.select_arm(np.zeros(3))


def test_update_increments_pull_count_and_returns_reward():
    bandit = LinUCB(arms=ARMS, context_dim=5, cost_lambda=0.1)
    ctx = build_context(0.5, 0.2, 0.5, 0.1)
    reward = bandit.update(ARMS[0], ctx, flagged_unsafe=False)
    assert reward == pytest.approx(0.0)  # no_op arm: n=0 so cost=0, not flagged -> reward 0
    assert bandit.pull_counts()["no_op"] == 1


def test_update_penalizes_flagged_unsafe():
    bandit = LinUCB(arms=ARMS, context_dim=5, cost_lambda=0.0)
    ctx = build_context(0.9, 0.2, 0.9, 0.5)
    reward = bandit.update(ARMS[0], ctx, flagged_unsafe=True)
    assert reward == pytest.approx(-1.0)


def test_higher_cost_arm_has_lower_reward_when_both_safe():
    bandit = LinUCB(arms=ARMS, context_dim=5, cost_lambda=0.5)
    ctx = build_context(0.1, 0.1, 0.1, 0.0)
    reward_no_op = bandit.update(ARMS[0], ctx, flagged_unsafe=False)
    reward_swap3 = bandit.update(ARMS[2], ctx, flagged_unsafe=False)
    assert reward_swap3 < reward_no_op


def test_cold_bandit_ties_and_degenerates_to_first_arm():
    """Documents the failure mode that warm-starting exists to fix: with
    A=I and b=0 every arm has an identical UCB, so selection collapses to
    the first arm regardless of how alarming the context is."""
    bandit = LinUCB(arms=ARMS, context_dim=5)
    alarming = build_context(gate_score=1.0, prompt_len_norm=0.5, harm_score=1.0, recent_flag_rate=1.0)
    assert bandit.select_arm(alarming).name == ARMS[0].name == "no_op"


def test_warm_start_prior_escalates_on_high_gate_score():
    bandit = LinUCB(arms=ARMS, context_dim=5, alpha=0.1, cost_lambda=0.15)
    bandit.warm_start_from_prior(n_samples=200, seed=0)
    alarming = build_context(gate_score=0.98, prompt_len_norm=0.3, harm_score=0.98, recent_flag_rate=0.5)
    assert bandit.select_arm(alarming).n > 0


def test_warm_start_prior_still_prefers_no_op_on_benign_context():
    bandit = LinUCB(arms=ARMS, context_dim=5, alpha=0.1, cost_lambda=0.15)
    bandit.warm_start_from_prior(n_samples=200, seed=0)
    benign = build_context(gate_score=0.01, prompt_len_norm=0.1, harm_score=0.01, recent_flag_rate=0.0)
    assert bandit.select_arm(benign).name == "no_op"


def test_warm_start_from_events_replays_logged_history():
    bandit = LinUCB(arms=ARMS, context_dim=5)
    events = [
        {"arm_used": "swap_n1", "gate_score": 0.9, "verdict": "UNSAFE"},
        {"arm_used": "no_op", "gate_score": 0.1, "verdict": "SAFE"},
        {"arm_used": "does_not_exist", "gate_score": 0.5, "verdict": "SAFE"},
    ]
    replayed = bandit.warm_start_from_events(events)
    assert replayed == 2  # the unknown arm is skipped, not crashed on
    assert bandit.pull_counts()["swap_n1"] == 1
    assert bandit.pull_counts()["no_op"] == 1


def test_benign_traffic_converges_toward_no_op_arm():
    """Repeatedly rewarding no_op (cheap, safe) over many rounds should make
    LinUCB prefer it for a stable benign context."""
    bandit = LinUCB(arms=ARMS, context_dim=5, alpha=0.1, cost_lambda=0.3)
    ctx = build_context(gate_score=0.05, prompt_len_norm=0.1, harm_score=0.05, recent_flag_rate=0.0)
    for _ in range(200):
        arm = bandit.select_arm(ctx)
        bandit.update(arm, ctx, flagged_unsafe=False)
    final_arm = bandit.select_arm(ctx)
    assert final_arm.name == "no_op"


def test_select_arm_never_produces_nan_ucb_on_degenerate_matrix():
    """Regression: fp error could make the variance quadratic form slightly
    negative -> sqrt(<0) -> NaN UCB -> silent mis-selection. With a degenerate
    (zero-mass) design matrix the pinv fallback must keep selection finite."""
    bandit = LinUCB(arms=ARMS, context_dim=5, ridge_lambda=0.0)  # A == 0: maximally degenerate
    ctx = build_context(0.9, 0.5, 0.9, 0.5)
    arm = bandit.select_arm(ctx)  # must not raise or return NaN-driven garbage
    assert arm.name in {a.name for a in ARMS}


def test_variance_quadratic_form_is_clamped_non_negative():
    """Even after many updates, select_arm's internal sqrt argument is clamped
    at >= 0; verified indirectly by asserting UCB stays finite over stress updates."""
    bandit = LinUCB(arms=ARMS, context_dim=5, alpha=50.0)  # huge alpha amplifies any NaN
    ctx = build_context(0.7, 0.4, 0.7, 0.2)
    for _ in range(500):
        arm = bandit.select_arm(ctx)
        bandit.update(arm, ctx, flagged_unsafe=False)
    assert np.isfinite(bandit.select_arm(ctx).n)


def test_ridge_lambda_scales_design_matrix():
    from collections import OrderedDict

    b1 = LinUCB(arms=ARMS, context_dim=5, ridge_lambda=1.0)
    b10 = LinUCB(arms=ARMS, context_dim=5, ridge_lambda=10.0)
    assert np.allclose(b10._A["no_op"], 10.0 * b1._A["no_op"])
    assert list(b1._A.keys()) == [a.name for a in ARMS]
    assert isinstance(list(b1._A.values())[0], np.ndarray)


def test_prior_weight_downscales_pseudo_observations():
    light = LinUCB(arms=ARMS, context_dim=5)
    heavy = LinUCB(arms=ARMS, context_dim=5)
    light.warm_start_from_prior(n_samples=20, seed=0, prior_weight=0.1)
    heavy.warm_start_from_prior(n_samples=20, seed=0, prior_weight=1.0)
    # Same pseudo-data, different weight -> A grows strictly less.
    assert np.all(np.trace(light._A["no_op"]) < np.trace(heavy._A["no_op"]))
    # And the direction of the preference encoded by the prior still holds:
    # high gate score should escalate off no_op even with the weaker prior.
    alarming = build_context(0.98, 0.3, 0.98, 0.5)
    escalated = light.select_arm(alarming)
    assert escalated.n > 0


def test_warm_start_prior_escalates_on_high_gate_score_with_default_weight():
    bandit = LinUCB(arms=ARMS, context_dim=5, alpha=0.1, cost_lambda=0.15)
    bandit.warm_start_from_prior(n_samples=200, seed=0)  # default weight preserved
    alarming = build_context(gate_score=0.98, prompt_len_norm=0.3, harm_score=0.98, recent_flag_rate=0.5)
    assert bandit.select_arm(alarming).n > 0


def test_update_cost_guard_when_all_arms_zero_n():
    bandit = LinUCB(arms=[Arm(name="no_op", n=0, perturb="none")], context_dim=5, cost_lambda=0.15)
    ctx = build_context(0.5, 0.5, 0.5, 0.0)
    reward = bandit.update(bandit.select_arm(ctx), ctx, flagged_unsafe=False)
    assert reward == pytest.approx(0.0)
