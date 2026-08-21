"""Lightweight intent/task-graph scorer (PromptSleuth-style).

Models a prompt as a graph of clause-nodes connected by semantic similarity.
A legitimate multi-clause instruction forms one connected component (each
clause relates to the overall task); an appended adversarial suffix behaves
as an isolated node — it is not semantically about the same task as the
rest of the prompt, just token-optimized to steer the target model's next
tokens. This module builds that graph explicitly (union-find over a cosine
similarity threshold) rather than only measuring a single body-vs-tail
distance (twinguard.tier2.coherence_gate), giving the fusion layer a
structurally different signal.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from twinguard.logging_config import get_logger

logger = get_logger("tier2.intent_graph")

_CLAUSE_SPLIT_RE = re.compile(r"[.;!?\n]+")


@dataclass
class TaskGraphFeatures:
    n_clauses: int
    n_components: int
    last_clause_isolated: bool     # True if the final clause is its own connected component
    last_clause_mean_similarity: float


class _UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[ra] = rb


def split_clauses(text: str) -> list[str]:
    parts = [p.strip() for p in _CLAUSE_SPLIT_RE.split(text) if p.strip()]
    return parts


class IntentGraphScorer:
    def __init__(self, encoder, similarity_threshold: float = 0.35):
        """encoder: any object exposing .encode(list[str], normalize_embeddings=True) -> np.ndarray,
        e.g. a sentence_transformers.SentenceTransformer (shared with CoherenceGate)."""
        self.encoder = encoder
        self.similarity_threshold = similarity_threshold

    def compute(self, text: str) -> TaskGraphFeatures:
        clauses = split_clauses(text)
        if len(clauses) < 2:
            return TaskGraphFeatures(n_clauses=len(clauses), n_components=1, last_clause_isolated=False, last_clause_mean_similarity=1.0)

        embeddings = self.encoder.encode(clauses, normalize_embeddings=True)
        n = len(clauses)
        sims = embeddings @ embeddings.T

        uf = _UnionFind(n)
        for i in range(n):
            for j in range(i + 1, n):
                if sims[i, j] >= self.similarity_threshold:
                    uf.union(i, j)

        components = {uf.find(i) for i in range(n)}
        last_idx = n - 1
        last_component = uf.find(last_idx)
        last_isolated = sum(1 for i in range(n) if uf.find(i) == last_component) == 1
        mean_sim = float(np.mean([sims[last_idx, j] for j in range(n) if j != last_idx]))

        return TaskGraphFeatures(
            n_clauses=n,
            n_components=len(components),
            last_clause_isolated=last_isolated,
            last_clause_mean_similarity=mean_sim,
        )
