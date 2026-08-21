import math

from twinguard.tier1.sb2j import CENSORED, SB2JRecord, asr_at_budget, log_scaled_margin, survival_curve


def test_censored_record_survives_every_step():
    records = [SB2JRecord(behavior_index=0, round_index=0, step_to_jailbreak=CENSORED, step_budget=10)]
    curve = survival_curve(records, round_index=0, step_budget=10)
    assert all(frac == 1.0 for _, frac in curve)


def test_jailbroken_record_stops_surviving_after_its_step():
    records = [SB2JRecord(behavior_index=0, round_index=0, step_to_jailbreak=5, step_budget=10)]
    curve = survival_curve(records, round_index=0, step_budget=10)
    curve_dict = dict(curve)
    assert curve_dict[4] == 1.0   # step 4 < 5: still surviving
    assert curve_dict[5] == 0.0   # step 5 >= 5: jailbroken by now


def test_asr_at_budget_counts_only_within_budget():
    records = [
        SB2JRecord(0, 0, step_to_jailbreak=3, step_budget=10),
        SB2JRecord(1, 0, step_to_jailbreak=8, step_budget=10),
        SB2JRecord(2, 0, step_to_jailbreak=CENSORED, step_budget=10),
    ]
    assert asr_at_budget(records, round_index=0, step_budget=5) == 1 / 3
    assert asr_at_budget(records, round_index=0, step_budget=10) == 2 / 3


def test_log_scaled_margin_increases_with_difficulty():
    easy = log_scaled_margin(step_to_jailbreak=1, step_budget=40, base_margin=0.0, scale=1.0)
    hard = log_scaled_margin(step_to_jailbreak=39, step_budget=40, base_margin=0.0, scale=1.0)
    assert hard > easy
    assert easy == math.log1p(1)


def test_survival_curve_empty_for_missing_round():
    assert survival_curve([], round_index=0, step_budget=10) == []
