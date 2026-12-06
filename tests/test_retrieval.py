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

    assert [d.metadata["user_id"] for d in alice_hits] == ["alice"]
    assert bob_hits == []  # bob's only chunk shares no word with the query
    assert hs.bm25_search("anything", "nobody") == []


def test_tokenize_drops_punctuation_case_and_stopwords():
    assert hs.tokenize("What is TCP? (See RFC-793, the spec.)") == ["tcp", "see", "rfc", "793", "spec"]
    assert hs.tokenize("What is the?") == []


def test_bm25_matches_words_with_punctuation_attached(make_chunk):
    # The old tokenizer split on whitespace only, so the query token "tcp?"
    # could never match "tcp," in the chunk.
    chunks = [
        make_chunk("TCP, unlike UDP, is connection-oriented.", idx=0),
        make_chunk("Lexical analysis produces tokens.", idx=1),
        make_chunk("A parser builds a syntax tree.", idx=2),
    ]
    hs.build_bm25_index(chunks, "punct")
    hits = hs.bm25_search("What is TCP?", "punct", k=5)
    assert [d.page_content for d in hits] == [chunks[0].page_content]


def test_bm25_returns_only_chunks_sharing_a_word(make_chunk):
    chunks = [make_chunk(t, idx=i) for i, t in enumerate(
        ["routing tables store paths", "the parser reads tokens", "routing uses metrics"])]
    hs.build_bm25_index(chunks, "overlap")
    hits = hs.bm25_search("how does routing work", "overlap", k=10)
    assert {d.page_content for d in hits} == {"routing tables store paths", "routing uses metrics"}
    assert hs.bm25_search("what is this?", "overlap", k=10) == []  # only stop words


def test_bm25_keeps_a_real_match_in_a_one_chunk_corpus(make_chunk):
    # With one document, BM25's IDF for a matching word is negative, so a
    # `score > 0` filter would wrongly drop the only (correct) result.
    hs.build_bm25_index([make_chunk("register allocation", idx=0)], "solo")
    assert len(hs.bm25_search("register", "solo", k=5)) == 1


def test_scoped_search_uses_the_same_tokenizer(make_chunk):
    chunks = [make_chunk("TCP, a transport protocol.", idx=0), make_chunk("unrelated text", idx=1)]

    class FakeStore:
        def similarity_search(self, query, k, filter):
            return []

        def get(self, where=None):
            return {"documents": [c.page_content for c in chunks], "metadatas": [c.metadata for c in chunks]}

    hits = hs.hybrid_search_scoped(FakeStore(), "TCP?", "doc.pdf", "u1", k=5)
    assert [d.page_content for d in hits] == ["TCP, a transport protocol."]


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
