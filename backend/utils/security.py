import re
import uuid
from pathlib import Path

from fastapi import HTTPException


# Hugging Face repo ids are either "name" or "org/name". Reject path-like
# values (absolute paths, traversal segments, backslashes, extra slashes) so a
# user-supplied id can never be interpreted as a local filesystem path.
_MODEL_ID_RE = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]*(?:/[A-Za-z0-9][A-Za-z0-9._-]*)?$"
)
_DATASET_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_PATH_COMPONENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def new_error_id() -> str:
    """Short opaque id attached to unexpected server errors for correlation."""
    return uuid.uuid4().hex[:8]


def sanitize_download_name(name: str, fallback: str = "download") -> str:
    """Return a header-safe filename component."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", name or "").strip("._")
    return cleaned or fallback


def safe_child_path(base_dir: Path, name: str) -> Path:
    """Resolve *name* beneath *base_dir*, rejecting traversal and empty names."""
    if not isinstance(name, str) or not name or name in {".", ".."}:
        raise HTTPException(status_code=400, detail="Invalid path")
    if "\x00" in name:
        raise HTTPException(status_code=400, detail="Invalid path")
    base = Path(base_dir).resolve()
    candidate = (base / name.replace("\\", "/")).resolve()
    if candidate == base or not candidate.is_relative_to(base):
        raise HTTPException(status_code=400, detail="Invalid path")
    return candidate


def validate_model_id(model_id: str) -> str:
    """Validate a Hugging Face model id and return it unchanged.

    Only ``name`` and ``org/name`` forms using safe characters are accepted.
    This prevents local-path access and traversal while still allowing any
    public Hub repository.
    """
    if not isinstance(model_id, str) or not model_id or len(model_id) > 200:
        raise ValueError("Invalid model_id")
    if (
        ".." in model_id
        or "\\" in model_id
        or model_id.startswith("/")
        or model_id.endswith("/")
        or model_id.count("/") > 1
    ):
        raise ValueError(f"Invalid model_id: {model_id!r}")
    if not _MODEL_ID_RE.match(model_id):
        raise ValueError(
            "Invalid model_id: expected 'name' or 'org/name' using letters, "
            "digits, '.', '_' and '-'"
        )
    return model_id


def validate_dataset_id(dataset_id: str) -> str:
    """Validate a dataset file id (a single safe filename component)."""
    if not isinstance(dataset_id, str) or not dataset_id or len(dataset_id) > 255:
        raise ValueError("Invalid dataset_id")
    if ".." in dataset_id or "/" in dataset_id or "\\" in dataset_id:
        raise ValueError(f"Invalid dataset_id: {dataset_id!r}")
    if not _DATASET_ID_RE.match(dataset_id):
        raise ValueError(
            "Invalid dataset_id: use letters, digits, '.', '_' and '-' only"
        )
    return dataset_id


def validate_relative_path(value: str, field: str = "path") -> str:
    """Validate a relative path made of safe components (no traversal)."""
    if not isinstance(value, str) or not value or len(value) > 512:
        raise ValueError(f"Invalid {field}")
    if "\\" in value or value.startswith("/") or "\x00" in value:
        raise ValueError(f"Invalid {field}: must be a relative path")
    parts = value.split("/")
    if len(parts) > 16 or any(
        not part or part in {".", ".."} or not _PATH_COMPONENT_RE.match(part)
        for part in parts
    ):
        raise ValueError(f"Invalid {field}: contains unsafe path segments")
    return value
