import math
from langchain_core.documents import Document
from typing import List

# Cross-encoder logits for ms-marco-MiniLM roughly span -11 (irrelevant) to +11
# (highly relevant). Same scale as the reranker's sigmoid so the two agree.
CE_SIGMOID_SCALE = 5.0
HIGH_THRESHOLD = 0.75   # sigmoid(ce/5) >= 0.75  <=>  ce >= ~5.5
MEDIUM_THRESHOLD = 0.5  # sigmoid(ce/5) >= 0.5   <=>  ce >= 0


def _sigmoid(x: float, scale: float = CE_SIGMOID_SCALE) -> float:
    return 1.0 / (1.0 + math.exp(-x / scale))


def calculate_evidence_confidence(chunks: List[Document]) -> dict:
    """
    How strongly does the retrieved evidence match the query?

    Uses ONLY the cross-encoder relevance score. The fused `combined_score` is
    good for *ranking* but useless as an absolute signal: its RRF part is
    normalised by the max RRF in the candidate set, so the top-RRF chunk always
    gets 1.0 and the best combined score could never drop below ~0.5. That made
    'low' confidence unreachable, which silently disabled query reformulation
    and the comparator's relevance gate.
    """
    if not chunks:
        return {"score": 0.0, "level": "none", "reason": "No chunks retrieved"}

    ce_scores = [float(c.metadata["rerank_score"]) for c in chunks if c.metadata.get("rerank_score") is not None]
    if not ce_scores:
        # Chunks never went through the reranker (e.g. a vector-only eval
        # variant) — we have no calibrated relevance signal.
        return {"score": 0.0, "level": "low", "reason": "No cross-encoder scores available",
                "top_score": None, "avg_score": None}

    top_score = max(ce_scores)
    avg_score = sum(ce_scores) / len(ce_scores)
    normalized = _sigmoid(top_score)

    if normalized >= HIGH_THRESHOLD:
        level = "high"
    elif normalized >= MEDIUM_THRESHOLD:
        level = "medium"
    else:
        level = "low"

    return {
        "score": round(normalized, 2),
        "level": level,
        "top_score": round(top_score, 2),
        "avg_score": round(avg_score, 2),
    }
