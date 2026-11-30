import json
from pathlib import Path
from typing import Dict, List, Optional
from core.memory.conversation import ConversationMemory
from core.utils.paths import validate_id

INDEX_DIR = Path("data/sessions")
MAX_STORED_CHATS = 30  # oldest chats drop off the sidebar list past this


class SessionMemoryManager:
    _sessions: Dict[str, ConversationMemory] = {}

    @classmethod
    def get(cls, session_id: str) -> ConversationMemory:
        # session_id becomes part of a file path — validate it so a value like
        # '../../config' can't read or write outside data/sessions/.
        validate_id(session_id, "session_id")
        if session_id not in cls._sessions:
            path = INDEX_DIR / f"{session_id}.json"
            cls._sessions[session_id] = ConversationMemory(history_file=str(path))
        return cls._sessions[session_id]

    @classmethod
    def clear_session(cls, session_id: str) -> None:
        if session_id in cls._sessions:
            cls._sessions[session_id].clear()

    @classmethod
    def active_session_count(cls) -> int:
        return len(cls._sessions)

    # --- Ownership: which user a chat session belongs to ---

    @classmethod
    def _owner_path(cls, session_id: str) -> Path:
        return INDEX_DIR / f"{validate_id(session_id, 'session_id')}.owner"

    @classmethod
    def get_owner(cls, session_id: str) -> Optional[str]:
        path = cls._owner_path(session_id)
        return path.read_text(encoding="utf-8").strip() if path.exists() else None

    @classmethod
    def claim_session(cls, user_id: str, session_id: str) -> bool:
        """
        Record user_id as the session's owner if it has none yet.
        Returns True if user_id owns the session (now or already), False if
        another user owns it.
        """
        validate_id(user_id, "user_id")
        owner = cls.get_owner(session_id)
        if owner is None:
            path = cls._owner_path(session_id)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(user_id, encoding="utf-8")
            return True
        return owner == user_id

    @classmethod
    def owns_session(cls, user_id: str, session_id: str) -> bool:
        return cls.get_owner(session_id) == user_id

    # --- Per-user chat list (sidebar) ---

    @classmethod
    def register_chat(cls, user_id: str, session_id: str, title: str) -> None:
        validate_id(user_id, "user_id")
        cls.claim_session(user_id, session_id)
        index_path = INDEX_DIR / f"index_{user_id}.json"
        index_path.parent.mkdir(parents=True, exist_ok=True)

        entries = []
        if index_path.exists():
            try:
                entries = json.loads(index_path.read_text(encoding="utf-8"))
            except Exception:
                entries = []

        if not any(e["session_id"] == session_id for e in entries):
            entries.insert(0, {"session_id": session_id, "title": title})
            entries = entries[:MAX_STORED_CHATS]  # cap it — oldest silently dropped
            index_path.write_text(json.dumps(entries, indent=2), encoding="utf-8")

    @classmethod
    def list_chats(cls, user_id: str) -> List[dict]:
        validate_id(user_id, "user_id")
        index_path = INDEX_DIR / f"index_{user_id}.json"
        if not index_path.exists():
            return []
        try:
            return json.loads(index_path.read_text(encoding="utf-8"))
        except Exception:
            return []
