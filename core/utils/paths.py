"""
Helpers that turn client-supplied names/IDs into safe filesystem paths.

user_id, session_id and upload filenames all come from the client (API
request, cookie, browser upload). Without validation, values like
'../../config.py' would let a caller read or overwrite files outside data/.
"""

import re
from pathlib import Path

from config import UPLOAD_DIR

# UUIDs, "default", and similar simple tokens. No dots or slashes, so a value
# can never escape the directory it is joined onto.
_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

ALLOWED_UPLOAD_EXTENSIONS = {".pdf", ".txt", ".docx"}


def validate_id(value: str, kind: str = "id") -> str:
    if not isinstance(value, str) or not _ID_PATTERN.fullmatch(value):
        raise ValueError(f"Invalid {kind}: must be 1-64 characters of letters, digits, '-' or '_'")
    return value


def safe_filename(filename: str) -> str:
    """Strip any directory parts and reject empty / hidden / unsupported names."""
    # Normalise Windows separators first so 'a\\..\\b.pdf' is handled too.
    name = Path(str(filename or "").replace("\\", "/")).name.strip()
    if not name or name.startswith("."):
        raise ValueError("Invalid filename")
    if Path(name).suffix.lower() not in ALLOWED_UPLOAD_EXTENSIONS:
        raise ValueError(f"Unsupported file type. Allowed: {sorted(ALLOWED_UPLOAD_EXTENSIONS)}")
    return name


def user_upload_path(user_id: str, filename: str, base_dir: Path = UPLOAD_DIR) -> Path:
    """
    Where an upload is stored: data/uploaded_docs/<user_id>/<filename>.
    One folder per user, so two users uploading 'notes.pdf' no longer
    overwrite each other's file on disk.
    """
    user_dir = Path(base_dir) / validate_id(user_id, "user_id")
    user_dir.mkdir(parents=True, exist_ok=True)
    return user_dir / safe_filename(filename)
