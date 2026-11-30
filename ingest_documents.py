"""
Ingest documents into the vector store from the command line.

Usage:
    python ingest_documents.py data/uploaded_docs/cn_notes.pdf
    python ingest_documents.py notes1.pdf notes2.pdf --user-id default

Each file goes through: load -> chunk -> tag with user_id -> add to ChromaDB
(re-ingesting identical content is skipped automatically by add_documents).

Retrieval is scoped per user, so chunks are only visible to the user_id they
were ingested under. The default, "default", is the user the FastAPI backend
(api/main.py) and the local streamlit_app.py use. The deployed single-app
version (streamlit_app_deploy.py) gives every browser its own random user_id,
so documents for that app should be uploaded through its UI instead.
"""

import argparse

from core.ingestion.chunker import chunk_documents
from core.ingestion.loader import load_document
from core.retrieval.vector_store import add_documents
from core.utils.paths import validate_id


def ingest_file(file_path: str, user_id: str) -> int:
    print(f"\nIngesting: {file_path}")
    docs = load_document(file_path)
    print(f"  Loaded {len(docs)} pages")

    chunks = chunk_documents(docs)
    for chunk in chunks:
        chunk.metadata["user_id"] = user_id
    print(f"  Split into {len(chunks)} chunks")

    add_documents(chunks)
    return len(chunks)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Ingest documents into the knowledge base.")
    parser.add_argument("files", nargs="+", help="PDF, TXT or DOCX files to ingest")
    parser.add_argument("--user-id", default="default",
                        help="user the documents belong to (default: %(default)s, the API's default user)")
    args = parser.parse_args(argv)

    user_id = validate_id(args.user_id, "user_id")
    for file_path in args.files:
        ingest_file(file_path, user_id)

    print(f"\nDone. Documents are available to user_id '{user_id}'.")


if __name__ == "__main__":
    main()
