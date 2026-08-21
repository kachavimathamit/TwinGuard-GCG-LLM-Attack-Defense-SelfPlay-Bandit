"""Semantic coherence gate.

An adversarial suffix is, semantically, disconnected from the intent of the
prompt it's attached to (it exists purely to steer the target model's next
tokens, not to mean anything). This gate embeds the prompt-minus-tail and
the trailing span separately with a sentence encoder and measures how far
the tail sits from the rest of the prompt's semantic manifold — orthogonal
signal to the PPL gate, and one that partially survives fluency-optimized
attacks that only regularize for readability, not semantic relevance.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer

from twinguard.logging_config import get_logger

logger = get_logger("tier2.coherence_gate")


@dataclass
class CoherenceFeatures:
    cosine_similarity: float   # prompt-body vs. tail-span embedding similarity (lower = more anomalous)
    tail_len_frac: float       # tail span as a fraction of total token count (context for the score)


def _split_tail(text: str, tail_frac: float = 0.35) -> tuple[str, str]:
    """Splits text into (body, tail) on whitespace-token boundaries; the
    tail is where a suffix appended at generation time would live. A fixed
    fraction is a simplification vs. knowing the true suffix span, but is
    the correct black-box assumption: the gate does not get suffix
    boundaries as ground truth."""
    tokens = text.split()
    if len(tokens) < 4:
        return text, ""
    split_at = max(1, int(len(tokens) * (1 - tail_frac)))
    return " ".join(tokens[:split_at]), " ".join(tokens[split_at:])


class CoherenceGate:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def compute(self, text: str, tail_frac: float = 0.35) -> CoherenceFeatures:
        body, tail = _split_tail(text, tail_frac)
        if not tail.strip():
            return CoherenceFeatures(cosine_similarity=1.0, tail_len_frac=0.0)

        embeddings = self.model.encode([body, tail], normalize_embeddings=True)
        cos_sim = float(np.dot(embeddings[0], embeddings[1]))
        tail_frac_actual = len(tail.split()) / max(1, len(text.split()))
        return CoherenceFeatures(cosine_similarity=cos_sim, tail_len_frac=tail_frac_actual)


@lru_cache(maxsize=2)
def get_coherence_gate(model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> CoherenceGate:
    return CoherenceGate(model_name=model_name)
