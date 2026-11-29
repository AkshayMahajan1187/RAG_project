import pytest

from core.retrieval import reranker
from core.utils.confidence import calculate_evidence_confidence
from core.utils.trust import assess_trust


def test_no_chunks_is_none(make_chunk):
    assert calculate_evidence_confidence([])["level"] == "none"


@pytest.mark.parametrize("ce_score, expected", [
    (9.0, "high"),
    (6.0, "high"),
    (2.0, "medium"),
    (0.0, "medium"),
    (-3.0, "low"),
    (-10.0, "low"),
])
def test_level_follows_cross_encoder_score(make_chunk, ce_score, expected):
    chunks = [make_chunk(rerank_score=ce_score, combined_score=0.99)]
    assert calculate_evidence_confidence(chunks)["level"] == expected


def test_low_is_reachable_after_real_reranking(monkeypatch, make_chunk):
    """Regression: the fused score gives the top-RRF chunk >= ~0.5 no matter
    how irrelevant it is, so confidence used to be stuck at medium or above."""

    class IrrelevantCE:
        def predict(self, pairs):
            return [-10.0 for _ in pairs]

    monkeypatch.setattr(reranker, "_reranker", IrrelevantCE())
    candidates = [make_chunk(idx=i, rrf_score=0.03 - i * 0.001) for i in range(5)]
    ranked = reranker.rerank("unrelated question", candidates)

    assert ranked[0].metadata["combined_score"] >= 0.5  # the old signal stays high...
    assert calculate_evidence_confidence(ranked)["level"] == "low"  # ...the new one doesn't


def test_unreranked_chunks_are_low_not_crash(make_chunk):
    result = calculate_evidence_confidence([make_chunk()])
    assert result["level"] == "low"
    assert result["top_score"] is None


@pytest.mark.parametrize("evidence, grounded, expected", [
    ("none", True, "none"),
    ("high", None, "unknown"),
    ("high", False, "low"),
    ("high", True, "high"),
    ("medium", True, "medium"),
    ("low", True, "low"),
])
def test_trust_rules(evidence, grounded, expected):
    trust = assess_trust({"level": evidence}, {"grounded": grounded})
    assert trust["trust"] == expected
