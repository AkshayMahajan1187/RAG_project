"""
Shared fixtures. Every test here runs offline: no Groq calls, no model
downloads. LLMs, the cross-encoder and the vector store are replaced by fakes.
"""

import sys
import types
from pathlib import Path

import pytest
from langchain_core.documents import Document

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# The embedder pulls in langchain_huggingface -> sentence-transformers -> torch.
# None of the unit tests embed anything, so register a stub module up front.
_fake_embedder = types.ModuleType("core.retrieval.embedder")
_fake_embedder.get_embedder = lambda: None
sys.modules.setdefault("core.retrieval.embedder", _fake_embedder)


class FakeResponse:
    def __init__(self, content: str):
        self.content = content


class FakeLLM:
    """Returns canned replies in order; records every call's messages."""

    def __init__(self, *replies: str, error: Exception = None):
        self.replies = list(replies)
        self.error = error
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)
        if self.error:
            raise self.error
        return FakeResponse(self.replies.pop(0) if self.replies else "")


@pytest.fixture
def make_chunk():
    def _make(text="some text", filename="doc.pdf", page=1, idx=0, user_id="u1", **meta):
        metadata = {
            "source": f"data/uploaded_docs/{user_id}/{filename}",
            "filename": filename,
            "page": page,
            "chunk_id": f"{filename}_page{page}_chunk{idx}",
            "user_id": user_id,
            **meta,
        }
        return Document(page_content=text, metadata=metadata)
    return _make
