"""Strict client/matter isolation, cache scoping, and structured error helpers."""
from __future__ import annotations

import hashlib
import json
import traceback
from pathlib import Path
from typing import Any

from vaidh.config import CACHE_DIR, MATTER_IDS, PUBLIC_SCOPE


class VaidhOperationError(RuntimeError):
    """Structured error carrying the failed stage and diagnostic details."""

    def __init__(self, stage: str, message: str, detail: str = "") -> None:
        super().__init__(message)
        self.stage = stage
        self.message = message
        self.detail = detail or traceback.format_exc()

    def to_dict(self) -> dict[str, str]:
        return {
            "status": "error",
            "stage": self.stage,
            "message": self.message,
            "detail": self.detail,
        }


class AccessDeniedError(VaidhOperationError):
    """Raised when a client attempts to read another client's private artifact."""

    def __init__(self, requesting_matter: str, target_owner: str, resource_id: str) -> None:
        super().__init__(
            stage="client_isolation",
            message=(
                f"Access denied: active matter '{requesting_matter}' cannot access "
                f"private resource '{resource_id}' owned by '{target_owner}'."
            ),
            detail=(
                f"requesting_matter={requesting_matter}, "
                f"target_owner={target_owner}, resource_id={resource_id}"
            ),
        )


def validate_matter_id(matter_id: str) -> str:
    """Validate and return a known matter identifier."""
    if matter_id not in MATTER_IDS:
        raise VaidhOperationError(
            stage="client_isolation",
            message=f"Unknown matter_id: {matter_id!r}. Expected one of {MATTER_IDS}.",
        )
    return matter_id


def check_access(active_matter_id: str, doc_owner: str, resource_id: str) -> bool:
    """Allow shared public corpus or exact same-matter private resource only."""
    validate_matter_id(active_matter_id)
    if doc_owner == PUBLIC_SCOPE or doc_owner == "shared_public":
        return True
    if doc_owner == active_matter_id:
        return True
    raise AccessDeniedError(active_matter_id, doc_owner, resource_id)


def filter_records_for_matter(records: list[dict[str, Any]], active_matter_id: str) -> list[dict[str, Any]]:
    """Return only public records and records owned by active_matter_id."""
    validate_matter_id(active_matter_id)
    allowed = []
    for rec in records:
        owner = rec.get("matter_id") or rec.get("scope") or PUBLIC_SCOPE
        if owner in (PUBLIC_SCOPE, "shared_public", "shared", active_matter_id):
            allowed.append(rec)
    return allowed


def scoped_cache_path(
    namespace: str,
    matter_id: str,
    key_payload: dict[str, Any],
    version_tag: str = "v1",
) -> Path:
    """Build a matter- and version-isolated cache file path."""
    validate_matter_id(matter_id)
    canonical = json.dumps(
        {"matter_id": matter_id, "version_tag": version_tag, **key_payload},
        sort_keys=True,
        ensure_ascii=False,
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    folder = CACHE_DIR / namespace / matter_id
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{version_tag}_{digest}.json"


def read_scoped_cache(
    namespace: str,
    matter_id: str,
    key_payload: dict[str, Any],
    version_tag: str = "v1",
) -> Any | None:
    """Read a cached JSON value strictly scoped to (namespace, matter_id, version_tag)."""
    path = scoped_cache_path(namespace, matter_id, key_payload, version_tag)
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    # Extra defense-in-depth check on stored ownership tag
    if data.get("_cache_matter_id") != matter_id or data.get("_cache_version_tag") != version_tag:
        return None
    return data.get("payload")


def write_scoped_cache(
    namespace: str,
    matter_id: str,
    key_payload: dict[str, Any],
    payload: Any,
    version_tag: str = "v1",
) -> Path:
    """Write a cached JSON value tagged with its owning matter and version."""
    path = scoped_cache_path(namespace, matter_id, key_payload, version_tag)
    wrapped = {
        "_cache_matter_id": matter_id,
        "_cache_version_tag": version_tag,
        "payload": payload,
    }
    path.write_text(json.dumps(wrapped, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def matter_has_private_meeting(matter_id: str) -> bool:
    """Only Client A has a private supplied meeting transcript (client_a_meeting.txt)."""
    validate_matter_id(matter_id)
    return matter_id == "matter-a"
