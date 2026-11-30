import sys
import types

import fitz
import pytest
from langchain_core.documents import Document

from core.ingestion.chunker import chunk_documents
from core.ingestion.loader import clean_text, load_document


def test_clean_text_strips_control_chars_and_extra_space():
    assert clean_text("Hello\x00\x0e   world\n\n\n\nnext") == "Hello world\n\nnext"


def test_load_pdf_skips_empty_pages(tmp_path):
    pdf_path = tmp_path / "notes.pdf"
    pdf = fitz.open()
    pdf.new_page().insert_text((72, 72), "Page one text")
    pdf.new_page()  # blank page
    pdf.new_page().insert_text((72, 72), "Page three text")
    pdf.save(pdf_path)
    pdf.close()

    docs = load_document(str(pdf_path))

    assert [d.metadata["page"] for d in docs] == [1, 3]
    assert docs[0].metadata["filename"] == "notes.pdf"
    assert docs[0].metadata["file_hash"] == docs[1].metadata["file_hash"]


def test_load_txt(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("plain text file", encoding="utf-8")
    [doc] = load_document(str(path))
    assert doc.page_content == "plain text file"
    assert doc.metadata["type"] == "txt"


def test_unsupported_and_missing_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_document(str(tmp_path / "missing.pdf"))
    bad = tmp_path / "x.csv"
    bad.write_text("a,b")
    with pytest.raises(ValueError):
        load_document(str(bad))


def test_chunk_ids_are_unique_and_stable():
    long_text = "Sentence about compilers. " * 100
    doc = Document(page_content=long_text, metadata={"filename": "c.pdf", "page": 2})
    chunks = chunk_documents([doc])
    ids = [c.metadata["chunk_id"] for c in chunks]

    assert len(chunks) > 1
    assert len(set(ids)) == len(ids)
    assert ids[0] == "c.pdf_page2_chunk0"
    assert ids == [c.metadata["chunk_id"] for c in chunk_documents([doc])]


def test_ingest_cli_tags_chunks_with_user_id(tmp_path, monkeypatch):
    """Regression: the CLI never set user_id, so add_documents crashed with KeyError."""
    added = []
    fake_vs = types.ModuleType("core.retrieval.vector_store")
    fake_vs.add_documents = lambda chunks: added.extend(chunks)
    monkeypatch.setitem(sys.modules, "core.retrieval.vector_store", fake_vs)
    monkeypatch.delitem(sys.modules, "ingest_documents", raising=False)
    import ingest_documents

    path = tmp_path / "a.txt"
    path.write_text("some content to ingest", encoding="utf-8")
    ingest_documents.main([str(path), "--user-id", "alice"])

    assert added and all(c.metadata["user_id"] == "alice" for c in added)

    with pytest.raises(ValueError):
        ingest_documents.main([str(path), "--user-id", "../etc"])
