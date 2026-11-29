"""
Manual end-to-end smoke run of the full pipeline against REAL models.

Not part of the pytest suite: it needs GROQ_API_KEY, downloads the embedding
and cross-encoder models, and spends Groq tokens. The fast, offline unit tests
live in tests/ and run with `pytest`.

Usage (from the repo root):
    python scripts/smoke_pipeline.py data/uploaded_docs/test.pdf data/uploaded_docs/test2.pdf
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.agents.planner import route_and_execute  # noqa: E402
from core.ingestion.chunker import chunk_documents  # noqa: E402
from core.ingestion.loader import load_document  # noqa: E402
from core.memory.conversation import ConversationMemory  # noqa: E402
from core.retrieval.hybrid_search import build_bm25_index, get_all_chunks  # noqa: E402
from core.retrieval.vector_store import add_documents, get_vector_store  # noqa: E402

USER_ID = "smoke_test"
QUERY = "what is code optimization"


def ingest(path: str) -> None:
    chunks = chunk_documents(load_document(path))
    for c in chunks:
        c.metadata["user_id"] = USER_ID
    add_documents(chunks)
    print(f"Ingested {path}: {len(chunks)} chunks")


def main(file_a: str, file_b: str) -> None:
    ingest(file_a)
    ingest(file_b)
    vector_store = get_vector_store()
    build_bm25_index(get_all_chunks(vector_store, USER_ID), USER_ID)

    memory = ConversationMemory(history_file="data/sessions/smoke_test.json")
    memory.clear()

    qa = route_and_execute(QUERY, vector_store, user_id=USER_ID, memory=memory)
    print(f"\n=== QA (expect intent=qa) — got {qa['intent']} ===")
    print(qa["answer"])
    print("confidence:", qa.get("confidence"))
    print("trust:", qa.get("trust"))

    follow = route_and_execute("why is it important?", vector_store, user_id=USER_ID, memory=memory)
    print(f"\n=== Follow-up — retrieval query: {follow.get('retrieval_query')} ===")
    print(follow["answer"])

    cmp_result = route_and_execute(
        f"compare how these two documents define {QUERY.removeprefix('what is ')}",
        vector_store, user_id=USER_ID,
        file_a=Path(file_a).name, file_b=Path(file_b).name, memory=memory,
    )
    print(f"\n=== Compare (expect intent=compare) — got {cmp_result['intent']} ===")
    print(cmp_result["answer"])


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)
    main(sys.argv[1], sys.argv[2])
