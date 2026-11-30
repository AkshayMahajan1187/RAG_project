import importlib
import sys

import pytest
from fastapi.testclient import TestClient

from core.memory import session_manager as sm_module
from core.memory.session_manager import SessionMemoryManager


class FakeStore:
    """Minimal stand-in for the Chroma vector store used by api.main."""

    def __init__(self):
        self.metadatas = [
            {"filename": "alice_notes.pdf", "user_id": "alice", "chunk_id": "a1"},
            {"filename": "bob_notes.pdf", "user_id": "bob", "chunk_id": "b1"},
        ]

    def get(self, where=None):
        rows = [m for m in self.metadatas if not where or m.get("user_id") == where.get("user_id")]
        return {"documents": ["text"] * len(rows), "metadatas": rows, "ids": [m["chunk_id"] for m in rows]}


@pytest.fixture
def client(tmp_path, monkeypatch):
    import core.retrieval.vector_store as vs
    monkeypatch.setattr(vs, "get_vector_store", lambda: FakeStore())
    monkeypatch.setattr(sm_module, "INDEX_DIR", tmp_path / "sessions")
    monkeypatch.setattr(SessionMemoryManager, "_sessions", {})
    sys.modules.pop("api.main", None)
    api_main = importlib.import_module("api.main")

    def fake_route(user_input, vector_store, user_id, file_a, file_b, memory):
        memory.add_turn(query=user_input, intent="qa", answer=f"answer for {user_id}")
        return {"intent": "qa", "answer": f"answer for {user_id}"}

    monkeypatch.setattr(api_main, "route_and_execute", fake_route)
    monkeypatch.setattr(api_main, "user_upload_path",
                        lambda user_id, name: __import__("core.utils.paths", fromlist=["x"])
                        .user_upload_path(user_id, name, base_dir=tmp_path / "uploads"))
    return TestClient(api_main.app)


def test_documents_are_scoped_to_user(client):
    assert client.get("/documents", params={"user_id": "alice"}).json() == {"documents": ["alice_notes.pdf"]}
    assert client.get("/documents", params={"user_id": "bob"}).json() == {"documents": ["bob_notes.pdf"]}


def test_sessions_and_history_are_private(client):
    assert client.post("/chat", json={"session_id": "s1", "user_id": "alice", "message": "hi"}).status_code == 200

    assert [s["session_id"] for s in client.get("/sessions", params={"user_id": "alice"}).json()["sessions"]] == ["s1"]
    assert client.get("/sessions", params={"user_id": "bob"}).json()["sessions"] == []

    assert client.get("/history/s1", params={"user_id": "alice"}).status_code == 200
    assert client.get("/history/s1", params={"user_id": "bob"}).status_code == 404
    # bob can't write into alice's session either
    assert client.post("/chat", json={"session_id": "s1", "user_id": "bob", "message": "x"}).status_code == 403


def test_bad_ids_are_rejected(client):
    assert client.post("/chat", json={"session_id": "../x", "message": "hi"}).status_code == 422
    assert client.get("/documents", params={"user_id": "../../etc"}).status_code == 400
    assert client.get("/history/..%2F..%2Fconfig").status_code in (400, 404)


def test_upload_rejects_unsafe_and_unsupported_names(client):
    resp = client.post("/upload", params={"user_id": "alice"},
                       files={"file": ("../../config.py", b"print('pwned')", "text/plain")})
    assert resp.status_code == 400
