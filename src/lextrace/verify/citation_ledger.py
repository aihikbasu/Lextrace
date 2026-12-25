"""Cryptographic Citation Ledger & Drift Detector (Novelty #5).

Hashes every cited legal passage into a tamper-evident, hash-chained JSONL ledger.
When a newer document version is uploaded (e.g., reply_v1 -> reply_v2), automatically
re-checks every previously saved citation and classifies drift:
  - VERIFIED                    : same version & exact passage hash intact
  - STALE_VERSION_TEXT_UNCHANGED: newer version exists, quoted text still matches
  - DRIFTED_CONTENT_CHANGED     : newer version altered cited amounts/dates/text
  - BROKEN_PASSAGE_NOT_FOUND    : cited span no longer exists in newer version
  - ACCESS_DENIED               : cross-tenant check blocked without leaking text
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from lextrace.ingestion.normalizer import normalize_legal_text
from lextrace.isolation import TenantAccessDeniedError, check_tenant_access
from lextrace.verify.symbolic import extract_amounts_canonical, extract_dates_iso

_GENESIS_HASH = "0" * 64


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _compute_chain_hash(entry_dict: dict[str, Any], prev_hash: str) -> str:
    payload = {k: v for k, v in entry_dict.items() if k != "chain_hash"}
    payload["prev_hash"] = prev_hash
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return _sha256_text(canonical)


@dataclass(frozen=True)
class CitationEntry:
    citation_id: str
    tenant_id: str
    document_id: str
    version_id: str
    evidence_owner: str
    offset_start: int
    offset_end: int
    claim_text: str
    quoted_text: str
    content_sha256: str
    recorded_at: str
    prev_hash: str
    chain_hash: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DriftReport:
    citation_id: str
    status: str
    original_version: str
    latest_version: str
    original_hash: str
    latest_hash: str | None
    changed_amounts: dict[str, list[float]] | None
    changed_dates: dict[str, list[str]] | None
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CitationLedger:
    """Append-only, hash-chained citation ledger with automated version drift auditing."""

    def __init__(self, ledger_path: str | Path) -> None:
        self.ledger_path = Path(ledger_path)
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.ledger_path.exists():
            self.ledger_path.write_text("", encoding="utf-8")

    def _load_all(self) -> list[CitationEntry]:
        entries: list[CitationEntry] = []
        for line in self.ledger_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            entries.append(CitationEntry(**json.loads(line)))
        return entries

    def record(
        self,
        *,
        citation_id: str,
        tenant_id: str,
        document_id: str,
        version_id: str,
        evidence_owner: str,
        offset_start: int,
        offset_end: int,
        claim_text: str,
        quoted_text: str,
    ) -> CitationEntry:
        """Append a tamper-evident hashed citation entry (enforcing tenant isolation)."""
        check_tenant_access(tenant_id, evidence_owner, f"{document_id}:{version_id}")

        existing = self._load_all()
        prev_hash = existing[-1].chain_hash if existing else _GENESIS_HASH
        content_hash = _sha256_text(normalize_legal_text(quoted_text))
        base: dict[str, Any] = {
            "citation_id": citation_id,
            "tenant_id": tenant_id,
            "document_id": document_id,
            "version_id": version_id,
            "evidence_owner": evidence_owner,
            "offset_start": int(offset_start),
            "offset_end": int(offset_end),
            "claim_text": claim_text,
            "quoted_text": quoted_text,
            "content_sha256": content_hash,
            "recorded_at": datetime.now(timezone.utc).isoformat(),
            "prev_hash": prev_hash,
        }
        chain_hash = _compute_chain_hash(base, prev_hash)
        entry = CitationEntry(**base, chain_hash=chain_hash)
        with self.ledger_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry.to_dict(), ensure_ascii=False) + "\n")
        return entry

    def verify_chain_integrity(self) -> dict[str, Any]:
        """Verify every hash link in the ledger to detect post-hoc tampering."""
        entries = self._load_all()
        expected_prev = _GENESIS_HASH
        for idx, e in enumerate(entries):
            if e.prev_hash != expected_prev:
                return {
                    "intact": False,
                    "checked_entries": idx + 1,
                    "tampered_at_citation_id": e.citation_id,
                    "reason": "prev_hash mismatch — ledger sequence altered or deleted.",
                }
            recomputed = _compute_chain_hash(e.to_dict(), expected_prev)
            if recomputed != e.chain_hash:
                return {
                    "intact": False,
                    "checked_entries": idx + 1,
                    "tampered_at_citation_id": e.citation_id,
                    "reason": "chain_hash mismatch — entry content modified after recording.",
                }
            expected_prev = e.chain_hash
        return {
            "intact": True,
            "checked_entries": len(entries),
            "tampered_at_citation_id": None,
            "reason": "All citation ledger hashes verified intact.",
        }

    def check_drift(
        self,
        entry: CitationEntry,
        *,
        active_tenant: str,
        latest_version_id: str,
        latest_document_text: str,
    ) -> DriftReport:
        """Compare a previously saved citation against the latest version of its document."""
        try:
            check_tenant_access(active_tenant, entry.evidence_owner, entry.document_id)
        except TenantAccessDeniedError as exc:
            return DriftReport(
                citation_id=entry.citation_id,
                status="ACCESS_DENIED",
                original_version=entry.version_id,
                latest_version=latest_version_id,
                original_hash=entry.content_sha256,
                latest_hash=None,
                changed_amounts=None,
                changed_dates=None,
                reason=exc.message,
            )

        norm_old = normalize_legal_text(entry.quoted_text)
        norm_new_doc = normalize_legal_text(latest_document_text)

        # Case 1: Exact same version
        if latest_version_id == entry.version_id:
            if norm_old in norm_new_doc:
                return DriftReport(
                    citation_id=entry.citation_id,
                    status="VERIFIED",
                    original_version=entry.version_id,
                    latest_version=latest_version_id,
                    original_hash=entry.content_sha256,
                    latest_hash=entry.content_sha256,
                    changed_amounts=None,
                    changed_dates=None,
                    reason="Citation matches current version exactly.",
                )
            return DriftReport(
                citation_id=entry.citation_id,
                status="BROKEN_PASSAGE_NOT_FOUND",
                original_version=entry.version_id,
                latest_version=latest_version_id,
                original_hash=entry.content_sha256,
                latest_hash=None,
                changed_amounts=None,
                changed_dates=None,
                reason="Cited passage is no longer found in the document text.",
            )

        # Case 2: Newer version exists, but exact quoted text is still unchanged
        if norm_old in norm_new_doc:
            return DriftReport(
                citation_id=entry.citation_id,
                status="STALE_VERSION_TEXT_UNCHANGED",
                original_version=entry.version_id,
                latest_version=latest_version_id,
                original_hash=entry.content_sha256,
                latest_hash=entry.content_sha256,
                changed_amounts=None,
                changed_dates=None,
                reason=f"Newer version ({latest_version_id}) exists, but quoted passage text is unchanged.",
            )

        # Case 3: Newer version changed the cited passage — extract exact numeric & date deltas
        slice_new = latest_document_text[entry.offset_start : min(entry.offset_end + 40, len(latest_document_text))]
        new_hash = _sha256_text(normalize_legal_text(slice_new)) if slice_new.strip() else None

        old_amts = sorted(extract_amounts_canonical(entry.quoted_text))
        new_amts = sorted(extract_amounts_canonical(slice_new))
        old_dates = sorted(extract_dates_iso(entry.quoted_text))
        new_dates = sorted(extract_dates_iso(slice_new))

        amt_diff = {"before": old_amts, "after": new_amts} if old_amts != new_amts else None
        date_diff = {"before": old_dates, "after": new_dates} if old_dates != new_dates else None

        return DriftReport(
            citation_id=entry.citation_id,
            status="DRIFTED_CONTENT_CHANGED",
            original_version=entry.version_id,
            latest_version=latest_version_id,
            original_hash=entry.content_sha256,
            latest_hash=new_hash,
            changed_amounts=amt_diff,
            changed_dates=date_diff,
            reason=(
                f"Citation drifted between {entry.version_id} and {latest_version_id}; "
                f"amount_changed={amt_diff is not None}, date_changed={date_diff is not None}."
            ),
        )

    def audit_document(
        self,
        *,
        active_tenant: str,
        document_id: str,
        latest_version_id: str,
        latest_document_text: str,
    ) -> list[DriftReport]:
        """Re-verify every saved citation tied to document_id after a version update."""
        reports = []
        for entry in self._load_all():
            if entry.document_id != document_id:
                continue
            reports.append(
                self.check_drift(
                    entry,
                    active_tenant=active_tenant,
                    latest_version_id=latest_version_id,
                    latest_document_text=latest_document_text,
                )
            )
        return reports
