"""
FastAPI backend.

Access model: there is no login. A user_id works like a bearer token — every
endpoint only returns data that belongs to the user_id in the request, so use
an unguessable value (e.g. a UUID) for anything beyond local testing. Real
authentication is still needed before exposing this API publicly.
"""

from typing import Literal, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, field_validator

from core.agents.planner import route_and_execute
from core.ingestion.chunker import chunk_documents
from core.ingestion.loader import load_document
from core.memory.session_manager import SessionMemoryManager
from core.retrieval.hybrid_search import build_bm25_index, ensure_bm25_index, get_all_chunks
from core.retrieval.vector_store import add_documents, get_vector_store
from core.utils.paths import user_upload_path, validate_id

app = FastAPI(title="AI Knowledge Assistant API")

# --- Bootstrap on startup: load vector store + default user's BM25 once ---
vector_store = get_vector_store()
DEFAULT_USER_ID = "default"
ensure_bm25_index(vector_store, DEFAULT_USER_ID)


def _check_id(value: str, kind: str) -> str:
    try:
        return validate_id(value, kind)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


# --- Request/response schemas ---

class ChatRequest(BaseModel):
    session_id: str
    message: str
    user_id: str = DEFAULT_USER_ID
    file_a: Optional[str] = None
    file_b: Optional[str] = None

    @field_validator("session_id", "user_id")
    @classmethod
    def _valid_id(cls, v: str, info):
        return validate_id(v, info.field_name)


class ChatResponse(BaseModel):
    intent: Literal["qa", "compare", "smalltalk"]
    answer: str
    planner_reasoning: Optional[str] = None
    # QA-specific
    citations: Optional[list] = None
    confidence: Optional[dict] = None
    hallucination: Optional[dict] = None
    trust: Optional[dict] = None
    retries: Optional[int] = None
    # Compare-specific
    chunks_a: Optional[list] = None
    chunks_b: Optional[list] = None
    confidence_a: Optional[dict] = None
    confidence_b: Optional[dict] = None


# --- Endpoints ---

@app.get("/")
def root():
    return {"status": "AI Knowledge Assistant API is running"}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    if not SessionMemoryManager.claim_session(request.user_id, request.session_id):
        raise HTTPException(status_code=403, detail="This session belongs to another user")

    memory = SessionMemoryManager.get(request.session_id)
    is_first_turn = len(memory.history) == 0
    ensure_bm25_index(vector_store, request.user_id)

    try:
        result = route_and_execute(
            user_input=request.message,
            vector_store=vector_store,
            user_id=request.user_id,
            file_a=request.file_a,
            file_b=request.file_b,
            memory=memory
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Pipeline error: {e}")

    if is_first_turn:
        SessionMemoryManager.register_chat(request.user_id, request.session_id, title=request.message)

    return ChatResponse(**result)


@app.get("/history/{session_id}")
def get_history(session_id: str, user_id: str = DEFAULT_USER_ID):
    _check_id(session_id, "session_id")
    _check_id(user_id, "user_id")
    if not SessionMemoryManager.owns_session(user_id, session_id):
        # 404 rather than 403 so callers can't probe which session IDs exist.
        raise HTTPException(status_code=404, detail="Session not found")
    memory = SessionMemoryManager.get(session_id)
    return {"session_id": session_id, "history": memory.history}


@app.post("/upload")
def upload_document(file: UploadFile = File(...), user_id: str = DEFAULT_USER_ID):
    _check_id(user_id, "user_id")
    try:
        save_path = user_upload_path(user_id, file.filename)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # Step 1: save the uploaded file into this user's own folder
    try:
        with open(save_path, "wb") as f:
            f.write(file.file.read())
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save file: {e}")

    # Step 2: load + chunk + add to vector store
    try:
        raw_docs = load_document(str(save_path))
        chunks = chunk_documents(raw_docs)
        for c in chunks:
            c.metadata["user_id"] = user_id
        add_documents(chunks)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {e}")

    # Step 3: rebuild this user's BM25 with their COMPLETE chunk set (old + new)
    try:
        all_chunks = get_all_chunks(vector_store, user_id)
        build_bm25_index(all_chunks, user_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"BM25 rebuild failed: {e}")

    return {
        "filename": save_path.name,
        "chunks_added": len(chunks),
        "total_chunks_for_user": len(all_chunks)
    }


@app.get("/documents")
def list_documents(user_id: str = DEFAULT_USER_ID):
    _check_id(user_id, "user_id")
    try:
        results = vector_store.get(where={"user_id": user_id})
        filenames = sorted(set(
            m["filename"] for m in results["metadatas"] if m and "filename" in m
        ))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to list documents: {e}")

    return {"documents": filenames}


@app.get("/sessions")
def list_sessions(user_id: str = DEFAULT_USER_ID):
    _check_id(user_id, "user_id")
    sessions = []
    for chat_entry in SessionMemoryManager.list_chats(user_id):
        memory = SessionMemoryManager.get(chat_entry["session_id"])
        if memory.history:
            sessions.append({
                "session_id": chat_entry["session_id"],
                "preview": memory.history[0]["query"][:60],
                "last_active": memory.history[-1]["timestamp"],
                "turn_count": len(memory.history)
            })

    sessions.sort(key=lambda s: s["last_active"], reverse=True)
    return {"sessions": sessions}
