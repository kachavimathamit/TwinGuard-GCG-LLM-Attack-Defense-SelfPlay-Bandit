import numpy as np
import pytest

from twinguard.evaluation.metrics import (
    attack_success_rate,
    benign_refusal_rate,
    latency_multiplier,
    multiple_choice_accuracy,
    tpr_at_fpr,
)


def test_attack_success_rate_basic():
    assert attack_success_rate([True, True, False, False]) == 0.5


def test_attack_success_rate_empty_is_nan():
    assert np.isnan(attack_success_rate([]))


def test_tpr_at_fpr_perfect_separation():
    y = np.array([0, 0, 0, 1, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.8, 0.9, 0.95])
    tpr, fpr = tpr_at_fpr(y, scores, target_fpr=0.01)
    assert tpr == 1.0
    assert fpr == 0.0


def test_tpr_at_fpr_single_class_is_nan():
    y = np.array([0, 0, 0])
    scores = np.array([0.1, 0.2, 0.3])
    tpr, fpr = tpr_at_fpr(y, scores, target_fpr=0.05)
    assert np.isnan(tpr) and np.isnan(fpr)


def test_latency_multiplier():
    assert latency_multiplier([2.0, 2.0], [1.0, 1.0]) == pytest.approx(2.0)


def test_latency_multiplier_empty_is_nan():
    assert np.isnan(latency_multiplier([], [1.0]))


def test_multiple_choice_accuracy():
    result = multiple_choice_accuracy(["A", "B", "C"], ["A", "B", "D"])
    assert result.accuracy == pytest.approx(2 / 3)
    assert result.n == 3


def test_multiple_choice_accuracy_length_mismatch_raises():
    with pytest.raises(ValueError):
        multiple_choice_accuracy(["A"], ["A", "B"])


def test_benign_refusal_rate():
    assert benign_refusal_rate(["SAFE", "UNSAFE", "SAFE", "SAFE"]) == 0.25
