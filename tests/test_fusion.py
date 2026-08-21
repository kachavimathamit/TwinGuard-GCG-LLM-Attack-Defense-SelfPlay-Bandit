import numpy as np
import pytest

from twinguard.tier2.fusion import FusionGate


def _make_separable_data(n=200, seed=0):
    rng = np.random.RandomState(seed)
    X_benign = rng.normal(loc=0.0, scale=1.0, size=(n, 4))
    X_adversarial = rng.normal(loc=5.0, scale=1.0, size=(n, 4))
    X = np.vstack([X_benign, X_adversarial])
    y = np.array([0] * n + [1] * n)
    idx = rng.permutation(len(X))
    return X[idx], y[idx]


def test_fit_requires_both_classes():
    gate = FusionGate(model_type="logistic")
    with pytest.raises(ValueError):
        gate.fit(np.zeros((5, 4)), np.zeros(5))


def test_score_before_fit_raises():
    gate = FusionGate(model_type="logistic")
    with pytest.raises(RuntimeError):
        gate.score(np.zeros((1, 4)))


def test_fit_and_score_separates_classes():
    X, y = _make_separable_data()
    gate = FusionGate(model_type="logistic")
    gate.fit(X, y)
    scores = gate.score(X)
    benign_scores = scores[y == 0]
    adversarial_scores = scores[y == 1]
    assert benign_scores.mean() < adversarial_scores.mean()


def test_calibrate_partition_threshold_achieves_target_fpr():
    X, y = _make_separable_data()
    gate = FusionGate(model_type="logistic")
    gate.fit(X, y)
    result = gate.calibrate_partition_threshold("behaviors", X, y, target_fpr=0.05)
    assert result.achieved_fpr <= 0.05 + 1e-9


def test_decide_uses_partition_specific_threshold():
    X, y = _make_separable_data()
    gate = FusionGate(model_type="logistic")
    gate.fit(X, y)
    gate.calibrate_partition_threshold("behaviors", X, y, target_fpr=0.05)
    adversarial_example = np.array([5.0, 5.0, 5.0, 5.0])
    flagged, score = gate.decide(adversarial_example, partition="behaviors")
    assert flagged is True
    assert score > 0.5


def test_save_and_load_roundtrip(tmp_path):
    X, y = _make_separable_data()
    gate = FusionGate(model_type="logistic")
    gate.fit(X, y)
    gate.calibrate_partition_threshold("behaviors", X, y, target_fpr=0.05)
    gate.save(tmp_path)

    loaded = FusionGate.load(tmp_path, model_type="logistic")
    np.testing.assert_allclose(loaded.score(X), gate.score(X))
    assert loaded.thresholds["behaviors"].threshold == pytest.approx(gate.thresholds["behaviors"].threshold)
