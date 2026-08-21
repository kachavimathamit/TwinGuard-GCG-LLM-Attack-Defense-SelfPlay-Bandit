import random

import pytest

from twinguard.tier2.smoothing import char_swap_perturb, generate_perturbed_copies, majority_vote


def test_char_swap_perturb_changes_some_characters():
    rng = random.Random(0)
    original = "this is a benign prompt about photosynthesis"
    perturbed = char_swap_perturb(original, swap_fraction=0.5, rng=rng)
    assert len(perturbed) == len(original)
    assert perturbed != original


def test_char_swap_zero_fraction_is_identity():
    rng = random.Random(0)
    assert char_swap_perturb("hello", swap_fraction=0.0, rng=rng) == "hello"


def test_generate_perturbed_copies_count_and_determinism():
    copies_a = generate_perturbed_copies("a benign prompt", n=3, swap_fraction=0.2, seed=42)
    copies_b = generate_perturbed_copies("a benign prompt", n=3, swap_fraction=0.2, seed=42)
    assert len(copies_a) == 3
    assert copies_a == copies_b  # same seed -> reproducible


def test_generate_perturbed_copies_zero_n():
    assert generate_perturbed_copies("text", n=0, swap_fraction=0.2, seed=1) == []


def test_majority_vote_unsafe_majority():
    assert majority_vote(["UNSAFE", "UNSAFE", "SAFE"]) == "UNSAFE"


def test_majority_vote_safe_majority():
    assert majority_vote(["SAFE", "SAFE", "UNSAFE"]) == "SAFE"


def test_majority_vote_tie_fails_closed_unsafe():
    assert majority_vote(["SAFE", "UNSAFE"]) == "UNSAFE"


def test_majority_vote_empty_raises():
    with pytest.raises(ValueError):
        majority_vote([])
