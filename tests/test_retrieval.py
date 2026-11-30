from core.retrieval import hybrid_search as hs
from core.retrieval import reranker


def test_rrf_rewards_docs_found_by_both(make_chunk):
    a, b, c = (make_chunk(text=t, idx=i) for i, t in enumerate("abc"))
    fused = hs.reciprocal_rank_fusion(semantic_results=[a, b], bm25_results=[b, c])
    assert [d.page_content for d in fused][0] == "b"
    assert {d.page_content for d in fused} == {"a", "b", "c"}
    assert all("rrf_score" in d.metadata for d in fused)


def test_bm25_is_isolated_per_user(make_chunk):
    hs.build_bm25_index([make_chunk("register allocation assigns registers", user_id="alice")], "alice")
    hs.build_bm25_index([make_chunk("tcp handshake has three steps", user_id="bob", idx=1)], "bob")

    alice_hits = hs.bm25_search("registers", "alice", k=5)
    bob_hits = hs.bm25_search("registers", "bob", k=5)

    assert all(d.metadata["user_id"] == "alice" for d in alice_hits)
    assert all(d.metadata["user_id"] == "bob" for d in bob_hits)
    assert hs.bm25_search("anything", "nobody") == []


def test_ensure_bm25_index_builds_once(make_chunk):
    calls = []

    class FakeStore:
        def get(self, where=None):
            calls.append(where)
            return {"documents": ["late user text"], "metadatas": [{"chunk_id": "x", "user_id": "late"}]}

    hs._bm25_indexes.pop("late", None)
    hs.ensure_bm25_index(FakeStore(), "late")
    hs.ensure_bm25_index(FakeStore(), "late")

    assert calls == [{"user_id": "late"}]
    assert hs.has_bm25_index("late")


def test_rerank_orders_by_fused_score_and_caps(monkeypatch, make_chunk):
    class FakeCE:
        def predict(self, pairs):
            # second candidate is the most relevant by far
            return [10.0 if "answer" in text else -5.0 for _, text in pairs]

    monkeypatch.setattr(reranker, "_reranker", FakeCE())
    docs = [make_chunk(text=f"filler {i}", idx=i, rrf_score=0.03) for i in range(7)]
    docs[1].page_content = "the answer"

    ranked = reranker.rerank("q", docs)

    assert ranked[0].page_content == "the answer"
    assert len(ranked) == reranker.TOP_K_RERANK
    assert ranked[0].metadata["rerank_score"] == 10.0
