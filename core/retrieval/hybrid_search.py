# core/retrieval/hybrid_search.py
import re

from langchain_chroma import Chroma
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi
from typing import List, Optional, Dict, Set
from config import TOP_K_RETRIEVAL

# ---------------------------------------------------------------------
# Tokenizer (shared by indexing and querying; they must match exactly)
# ---------------------------------------------------------------------
# Was `text.lower().split()`, which keeps punctuation attached to words, so the
# query token "tcp?" never matched "tcp," or "(tcp)" in a chunk. Now: lowercase,
# split on anything that isn't a letter/digit/underscore, and drop common
# English function words. Without the stop-word list, almost every chunk shares
# a word like "the" or "is" with the question, so "no matching words" (below)
# would never filter anything.
# Bump BM25_TOKENIZER_VERSION whenever this changes: saved benchmark results
# from the old tokenizer are then not mixed with new ones.
BM25_TOKENIZER_VERSION = 2

_TOKEN_PATTERN = re.compile(r"\w+")
STOPWORDS = frozenset("""
a an the and or but if then than so as of in on at to for from by with into onto about
over under between through during before after above below up down out off again
is are was were be been being am do does did doing has have had having
it its this that these those there here what which who whom whose when where why how
i me my we our us you your he him his she her they them their
can could should would will shall may might must
not no nor only own same such too very just also any all each both few more most other some
""".split())


def tokenize(text: str) -> List[str]:
    return [t for t in _TOKEN_PATTERN.findall(text.lower()) if t not in STOPWORDS]


def _top_k_matching(index: BM25Okapi, token_sets: List[Set[str]], chunks: List[Document],
                    query: str, k: int) -> List[Document]:
    """Top-k chunks by BM25 score, keeping only chunks that share at least one
    query token. Chunks with no matching word used to be returned too (with a
    score of 0), and RRF then gave them rank credit just for being in the list.
    Filtering on word overlap instead of `score > 0` matters for tiny corpora,
    where BM25's IDF can be zero or negative even for a real match."""
    query_tokens = tokenize(query)
    if not query_tokens:
        return []
    query_set = set(query_tokens)
    scores = index.get_scores(query_tokens)
    matching = [i for i, tokens in enumerate(token_sets) if tokens & query_set]
    matching.sort(key=lambda i: scores[i], reverse=True)
    return [chunks[i] for i in matching[:k]]


# was: single global _bm25_index/_bm25_chunks. now: one BM25 index per user_id,
# so different users' documents never get mixed in keyword search.
_bm25_indexes: Dict[str, BM25Okapi] = {}
_bm25_chunks: Dict[str, List[Document]] = {}
_bm25_token_sets: Dict[str, List[Set[str]]] = {}


def build_bm25_index(chunks: List[Document], user_id: str) -> None:
    tokenized_corpus = [tokenize(doc.page_content) for doc in chunks]
    _bm25_indexes[user_id] = BM25Okapi(tokenized_corpus) if chunks else None
    _bm25_chunks[user_id] = chunks
    _bm25_token_sets[user_id] = [set(tokens) for tokens in tokenized_corpus]
    print(f"BM25 index built for user {user_id} with {len(chunks)} chunks")


def has_bm25_index(user_id: str) -> bool:
    return user_id in _bm25_indexes


def ensure_bm25_index(vector_store: Chroma, user_id: str) -> None:
    """Build this user's BM25 index from the vector store if this process
    hasn't built it yet (e.g. after a server restart). Without this, hybrid
    search silently degrades to semantic-only for everyone except the user
    whose index was built at startup."""
    if not has_bm25_index(user_id):
        build_bm25_index(get_all_chunks(vector_store, user_id), user_id)


def semantic_search(vector_store: Chroma, query: str, user_id: str, k: int = TOP_K_RETRIEVAL) -> List[Document]:
    return vector_store.similarity_search(query, k=k, filter={"user_id": user_id})


def bm25_search(query: str, user_id: str, k: int = TOP_K_RETRIEVAL) -> List[Document]:
    index = _bm25_indexes.get(user_id)
    chunks = _bm25_chunks.get(user_id)
    if index is None or not chunks:
        return []  # this user has no docs yet — not an error, just empty
    return _top_k_matching(index, _bm25_token_sets[user_id], chunks, query, k)


def reciprocal_rank_fusion(
    semantic_results: List[Document],
    bm25_results: List[Document],
    k: int = 60  # RRF constant, 60 is standard
) -> List[Document]:
    scores = {}

    for rank, doc in enumerate(semantic_results):
        doc_id = doc.metadata.get("chunk_id", doc.page_content[:50])
        scores[doc_id] = scores.get(doc_id, 0) + 1 / (k + rank + 1)

    for rank, doc in enumerate(bm25_results):
        doc_id = doc.metadata.get("chunk_id", doc.page_content[:50])
        scores[doc_id] = scores.get(doc_id, 0) + 1 / (k + rank + 1)

    id_to_doc = {}
    for doc in semantic_results + bm25_results:
        doc_id = doc.metadata.get("chunk_id", doc.page_content[:50])
        if doc_id not in id_to_doc:
            id_to_doc[doc_id] = doc

    sorted_ids = sorted(scores, key=lambda x: scores[x], reverse=True)

    result = []
    for doc_id in sorted_ids:
        doc = id_to_doc[doc_id]
        doc.metadata["rrf_score"] = round(scores[doc_id], 4)
        result.append(doc)

    return result


def hybrid_search(
    vector_store: Chroma,
    query: str,
    user_id: str,
    k: int = TOP_K_RETRIEVAL
) -> List[Document]:
    semantic_results = semantic_search(vector_store, query, user_id, k=k)
    bm25_results = bm25_search(query, user_id, k=k)
    fused = reciprocal_rank_fusion(semantic_results, bm25_results)
    return fused[:k]


def get_chunks_for_source(vector_store: Chroma, source: str, user_id: str) -> List[Document]:
    """Fetch all chunks belonging to one specific document for THIS user."""
    results = vector_store.get(where={"$and": [{"filename": source}, {"user_id": user_id}]})
    chunks = []
    if results and results.get("documents"):
        for doc_text, metadata in zip(results["documents"], results["metadatas"]):
            chunks.append(Document(page_content=doc_text, metadata=metadata))
    return chunks


def hybrid_search_scoped(vector_store: Chroma, query: str, source: str, user_id: str, k: int = TOP_K_RETRIEVAL) -> List[Document]:
    """
    Same idea as hybrid_search(), but scoped to a single document instead of
    the whole knowledge base — used for document comparison. Now also scoped
    to user_id so comparison can't pull another user's document.
    """
    semantic_results = vector_store.similarity_search(
        query, k=k, filter={"$and": [{"filename": source}, {"user_id": user_id}]}
    )

    doc_chunks = get_chunks_for_source(vector_store, source, user_id)
    if not doc_chunks:
        return semantic_results  # nothing to build a BM25 index from, fall back to semantic-only

    tokenized_corpus = [tokenize(c.page_content) for c in doc_chunks]
    temp_bm25 = BM25Okapi(tokenized_corpus)
    bm25_results = _top_k_matching(temp_bm25, [set(t) for t in tokenized_corpus], doc_chunks, query, k)

    fused = reciprocal_rank_fusion(semantic_results, bm25_results)
    return fused[:k]


def get_all_chunks(vector_store: Chroma, user_id: Optional[str] = None) -> List[Document]:
    """Fetch chunks currently in the vector store. Pass user_id to scope to one
    user (used to build their BM25 index); omit only for admin/debug purposes."""
    results = vector_store.get(where={"user_id": user_id}) if user_id else vector_store.get()
    chunks = []
    if results and results.get("documents"):
        for doc_text, metadata in zip(results["documents"], results["metadatas"]):
            chunks.append(Document(page_content=doc_text, metadata=metadata))
    return chunks