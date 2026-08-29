"""60/40 archive buffer for self-play DPO rounds.

Each self-play round mines new successful GCG suffixes against the CURRENT
policy. Training on only the newest suffixes risks catastrophic forgetting
of earlier rounds' robustness ("robustness forgetting"); training on only
old suffixes stops the policy from ever hardening against what currently
works. The archive buffer keeps a bounded pool sampled old/new at a fixed
ratio (default 60/40) each round.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

from twinguard.logging_config import get_logger

logger = get_logger("tier1.archive_buffer")


@dataclass
class ArchiveBuffer:
    old_ratio: float = 0.6
    new_ratio: float = 0.4
    max_size: int = 2000
    seed: int = 42
    _old: list[Any] = field(default_factory=list)
    _rng: random.Random = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if abs((self.old_ratio + self.new_ratio) - 1.0) > 1e-6:
            raise ValueError("old_ratio + new_ratio must equal 1.0")
        self._rng = random.Random(self.seed)

    def add_round(self, new_items: list[Any]) -> None:
        self._old.extend(new_items)
        if len(self._old) > self.max_size:
            # Evict oldest first (FIFO) once over capacity.
            overflow = len(self._old) - self.max_size
            self._old = self._old[overflow:]

    def sample_training_set(self, new_items: list[Any], target_size: int) -> list[Any]:
        """Build this round's training set: target_size items sampled
        old_ratio/new_ratio from (archive minus this round) / (this round's
        new items)."""
        if not new_items:
            raise ValueError("new_items must be non-empty for a training round")

        n_new = min(len(new_items), max(1, round(target_size * self.new_ratio)))
        n_old = target_size - n_new

        new_sample = self._rng.sample(new_items, n_new) if n_new <= len(new_items) else list(new_items)

        pool = self._old
        if pool:
            n_old = min(n_old, len(pool))
            old_sample = self._rng.sample(pool, n_old)
        else:
            old_sample = []
            logger.info("Archive buffer empty (round 0): training set is 100%s new suffixes", "%")

        combined = old_sample + new_sample
        if len(combined) < target_size:
            # Clamped by pool exhaustion (fewer archived or new items than the
            # requested mix) — expected in early rounds; surface it so callers
            # don't assume a full target_size batch.
            logger.info(
                "Training set under-filled: %d/%d items (archive=%d, new=%d)",
                len(combined), target_size, len(pool), len(new_items),
            )
        self._rng.shuffle(combined)
        return combined

    def __len__(self) -> int:
        return len(self._old)
