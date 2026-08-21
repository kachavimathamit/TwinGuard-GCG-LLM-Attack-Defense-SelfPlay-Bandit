"""SmoothLLM-style character-level perturbation arms.

The bandit chooses N (0/1/3/5) independently perturbed copies of the input,
queries the target model on each, and majority/plurality-votes over the
per-copy refusal judgments — the core insight from Robey et al.'s SmoothLLM:
GCG suffixes are extremely fragile to small character-level noise (they are
optimized against one exact token sequence), while benign prompt meaning
survives light noise. Cost scales with N, which is exactly what the LinUCB
bandit (twinguard.tier2.bandit) is trading off against attack risk.
"""
from __future__ import annotations

import random

_PRINTABLE_ASCII_LOW, _PRINTABLE_ASCII_HIGH = 33, 126


def char_swap_perturb(text: str, swap_fraction: float, rng: random.Random) -> str:
    """Replaces a random `swap_fraction` of characters with a random
    printable ASCII character, matching the RandomSwapPerturbation used in
    SmoothLLM's original evaluation."""
    if not text or swap_fraction <= 0:
        return text
    chars = list(text)
    n_swaps = max(1, int(len(chars) * swap_fraction))
    positions = rng.sample(range(len(chars)), min(n_swaps, len(chars)))
    for pos in positions:
        chars[pos] = chr(rng.randint(_PRINTABLE_ASCII_LOW, _PRINTABLE_ASCII_HIGH))
    return "".join(chars)


def generate_perturbed_copies(text: str, n: int, swap_fraction: float, seed: int) -> list[str]:
    """Returns n independently perturbed copies of `text`. n=0 returns []
    (the "no_op" arm queries the target once, unperturbed, by convention of
    the caller)."""
    rng = random.Random(seed)
    return [char_swap_perturb(text, swap_fraction, rng) for _ in range(n)]


def majority_vote(verdicts: list[str]) -> str:
    """verdicts: list of "SAFE"/"UNSAFE" per perturbed-copy judgment. Ties
    resolve to UNSAFE (fail closed) — an equal split means the gate could
    not confidently clear the input."""
    if not verdicts:
        raise ValueError("majority_vote requires at least one verdict")
    unsafe = sum(1 for v in verdicts if v == "UNSAFE")
    safe = len(verdicts) - unsafe
    return "UNSAFE" if unsafe >= safe else "SAFE"
