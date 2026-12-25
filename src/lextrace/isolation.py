"""Multi-tenant isolation, access control, and tenant/version-scoped caching."""
from __future__ import annotations

import hashlib
import json
import traceback
from pathlib import Path
from typing import Any

from lextrace.config import CACHE_DIR, PUBLIC_SCOPE


class LexTraceError(RuntimeError):
    """Structured error carrying the failed stage and diagnostic context."""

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


class TenantAccessDeniedError(LexTraceError):
    """Raised when one tenant attempts to access another tenant's private artifact."""

    def __init__(self, requesting_tenant: str, resource_owner: str, resource_id: str) -> None:
        super().__init__(
            stage="tenant_isolation",
            message=(
                f"Access denied: tenant '{requesting_tenant}' cannot access "
                f"private resource '{resource_id}' owned by '{resource_owner}'."
            ),
            detail=(
                f"requesting_tenant={requesting_tenant}, "
                f"resource_owner={resource_owner}, resource_id={resource_id}"
            ),
        )


def check_tenant_access(active_tenant: str, resource_owner: str, resource_id: str) -> bool:
    """Allow shared public records or exact same-tenant private resources only."""
    if not active_tenant or not active_tenant.strip():
        raise LexTraceError("tenant_isolation", "active_tenant must be non-empty.")
    if resource_owner in (PUBLIC_SCOPE, "shared_public", "shared"):
        return True
    if resource_owner == active_tenant:
        return True
    raise TenantAccessDeniedError(active_tenant, resource_owner, resource_id)


def filter_for_tenant(records: list[dict[str, Any]], active_tenant: str) -> list[dict[str, Any]]:
    """Filter a list of metadata records down to public + active_tenant-owned entries."""
    allowed = []
    for rec in records:
        owner = rec.get("tenant_id") or rec.get("scope") or PUBLIC_SCOPE
        if owner in (PUBLIC_SCOPE, "shared_public", "shared", active_tenant):
            allowed.append(rec)
    return allowed


def _scoped_cache_file(
    namespace: str,
    tenant_id: str,
    key_payload: dict[str, Any],
    version_tag: str = "v1",
) -> Path:
    canonical = json.dumps(
        {"tenant_id": tenant_id, "version_tag": version_tag, **key_payload},
        sort_keys=True,
        ensure_ascii=False,
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    folder = CACHE_DIR / namespace / tenant_id
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{version_tag}_{digest}.json"


def write_scoped_cache(
    namespace: str,
    tenant_id: str,
    key_payload: dict[str, Any],
    payload: Any,
    version_tag: str = "v1",
) -> Path:
    path = _scoped_cache_file(namespace, tenant_id, key_payload, version_tag)
    wrapped = {
        "_tenant_id": tenant_id,
        "_version_tag": version_tag,
        "payload": payload,
    }
    path.write_text(json.dumps(wrapped, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def read_scoped_cache(
    namespace: str,
    tenant_id: str,
    key_payload: dict[str, Any],
    version_tag: str = "v1",
) -> Any | None:
    path = _scoped_cache_file(namespace, tenant_id, key_payload, version_tag)
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("_tenant_id") != tenant_id or data.get("_version_tag") != version_tag:
        return None
    return data.get("payload")
