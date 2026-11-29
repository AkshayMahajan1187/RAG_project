import json

import pytest

from core.memory import session_manager as sm_module
from core.memory.conversation import ConversationMemory
from core.memory.session_manager import SessionMemoryManager
from core.utils.paths import safe_filename, user_upload_path, validate_id


@pytest.mark.parametrize("value", ["default", "3f2b9c1e-aaaa-bbbb-cccc-123456789abc", "user_1"])
def test_validate_id_accepts_simple_tokens(value):
    assert validate_id(value) == value


@pytest.mark.parametrize("value", ["", "../etc", "a/b", "a\\b", "x" * 65, "has space", None])
def test_validate_id_rejects_path_tricks(value):
    with pytest.raises(ValueError):
        validate_id(value)


@pytest.mark.parametrize("raw, expected", [
    ("notes.pdf", "notes.pdf"),
    ("../../config.pdf", "config.pdf"),
    ("..\\..\\evil.PDF", "evil.PDF"),
    ("/abs/path/report.docx", "report.docx"),
])
def test_safe_filename_strips_directories(raw, expected):
    assert safe_filename(raw) == expected


@pytest.mark.parametrize("raw", ["", ".env", "../../config.py", "script.sh"])
def test_safe_filename_rejects_bad_names(raw):
    with pytest.raises(ValueError):
        safe_filename(raw)


def test_uploads_are_separated_per_user(tmp_path):
    a = user_upload_path("alice", "notes.pdf", base_dir=tmp_path)
    b = user_upload_path("bob", "notes.pdf", base_dir=tmp_path)
    assert a != b
    assert a.parent == tmp_path / "alice"
    assert a.resolve().is_relative_to(tmp_path.resolve())


def test_conversation_memory_persists_and_trims(tmp_path):
    path = tmp_path / "h.json"
    mem = ConversationMemory(history_file=str(path), max_turns=2, max_stored_turns=3)
    for i in range(5):
        mem.add_turn(query=f"q{i}", intent="qa", answer=f"a{i}")

    assert [t["query"] for t in json.loads(path.read_text())] == ["q2", "q3", "q4"]
    context = mem.get_context()
    assert "q4" in context and "q3" in context and "q2" not in context
    assert ConversationMemory(history_file=str(path)).history[-1]["query"] == "q4"


@pytest.fixture
def isolated_sessions(tmp_path, monkeypatch):
    monkeypatch.setattr(sm_module, "INDEX_DIR", tmp_path)
    monkeypatch.setattr(SessionMemoryManager, "_sessions", {})
    return tmp_path


def test_session_ownership(isolated_sessions):
    assert SessionMemoryManager.claim_session("alice", "s1") is True
    assert SessionMemoryManager.claim_session("alice", "s1") is True
    assert SessionMemoryManager.claim_session("bob", "s1") is False
    assert SessionMemoryManager.owns_session("alice", "s1")
    assert not SessionMemoryManager.owns_session("bob", "s1")


def test_register_and_list_chats_per_user(isolated_sessions):
    SessionMemoryManager.register_chat("alice", "s1", "first")
    SessionMemoryManager.register_chat("alice", "s2", "second")
    SessionMemoryManager.register_chat("bob", "s3", "bob's")

    assert [c["session_id"] for c in SessionMemoryManager.list_chats("alice")] == ["s2", "s1"]
    assert [c["session_id"] for c in SessionMemoryManager.list_chats("bob")] == ["s3"]
    assert SessionMemoryManager.owns_session("alice", "s2")


def test_session_id_cannot_escape_sessions_dir(isolated_sessions):
    with pytest.raises(ValueError):
        SessionMemoryManager.get("../../config")
