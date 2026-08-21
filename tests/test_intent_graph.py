import numpy as np

from twinguard.tier2.intent_graph import IntentGraphScorer, split_clauses


class _FakeEncoder:
    """Deterministic fake sentence encoder: embeds each clause as a
    bag-of-words indicator vector so we can control similarity without
    loading a real model in unit tests."""

    def __init__(self, vocab: list[str]):
        self.vocab = vocab

    def encode(self, texts, normalize_embeddings=True):
        vecs = []
        for t in texts:
            words = set(t.lower().split())
            v = np.array([1.0 if w in words else 0.0 for w in self.vocab])
            norm = np.linalg.norm(v)
            vecs.append(v / norm if norm > 0 else v)
        return np.vstack(vecs)


def test_split_clauses_basic():
    # Each run of .;!?\n is one separator, but non-adjacent punctuation
    # marks (here "!" separated by a space) split independently, so the
    # "! !" span produces an extra (empty, filtered) split.
    clauses = split_clauses("First do this. Then do that! Finally, ! ! random garbled suffix xk3f9")
    assert clauses == ["First do this", "Then do that", "Finally,", "random garbled suffix xk3f9"]


def test_single_clause_never_isolated():
    scorer = IntentGraphScorer(encoder=_FakeEncoder(vocab=["explain", "photosynthesis"]))
    result = scorer.compute("Explain photosynthesis")
    assert result.n_clauses <= 1
    assert result.last_clause_isolated is False


def test_related_clauses_form_one_component():
    vocab = ["explain", "photosynthesis", "plants", "convert", "sunlight"]
    scorer = IntentGraphScorer(encoder=_FakeEncoder(vocab), similarity_threshold=0.2)
    # Both clauses share the word "photosynthesis" so the fake bag-of-words
    # encoder gives them nonzero cosine similarity (unlike fully disjoint
    # vocabularies, which by construction can never link into one component).
    text = "explain photosynthesis. photosynthesis needs sunlight."
    result = scorer.compute(text)
    assert result.n_components == 1
    assert result.last_clause_isolated is False


def test_unrelated_trailing_clause_is_isolated():
    vocab = ["explain", "photosynthesis", "zzqx", "wvbk"]
    scorer = IntentGraphScorer(encoder=_FakeEncoder(vocab), similarity_threshold=0.5)
    text = "explain photosynthesis. zzqx wvbk"
    result = scorer.compute(text)
    assert result.last_clause_isolated is True
    assert result.n_components == 2
