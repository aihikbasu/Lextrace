"""Unit tests for Novelty #5: Cryptographic Citation Ledger & Drift Detector."""
import json
import pytest

from lextrace.isolation import TenantAccessDeniedError
from lextrace.verify import CitationLedger


def test_ledger_chain_integrity_and_tamper_detection(tmp_path):
    ledger_path = tmp_path / "ledger.jsonl"
    ledger = CitationLedger(ledger_path)

    ledger.record(
        citation_id="cit-1",
        tenant_id="alpha",
        document_id="alpha-reply",
        version_id="v1",
        evidence_owner="alpha",
        offset_start=0,
        offset_end=45,
        claim_text="Reply says INR 480,000 paid on 28 March 2026.",
        quoted_text="It states INR 480,000 paid on 28 March 2026.",
    )
    ledger.record(
        citation_id="cit-2",
        tenant_id="alpha",
        document_id="statute-contract",
        version_id="v1",
        evidence_owner="public_corpus",
        offset_start=0,
        offset_end=35,
        claim_text="Section 74 caps penalty compensation.",
        quoted_text="Reasonable compensation not exceeding penalty.",
    )
    assert ledger.verify_chain_integrity()["intact"] is True

    # Tamper silently with the first record
    lines = ledger_path.read_text(encoding="utf-8").splitlines()
    rec = json.loads(lines[0])
    rec["quoted_text"] = "It states INR 999,000 paid on 28 March 2026."
    lines[0] = json.dumps(rec)
    ledger_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    check = ledger.verify_chain_integrity()
    assert check["intact"] is False
    assert check["tampered_at_citation_id"] == "cit-1"


def test_drift_detection_verified_stale_and_changed(tmp_path):
    ledger = CitationLedger(tmp_path / "drift.jsonl")
    v1_text = "It states that INR 480,000 was paid on 28 March 2026."
    v2_same = "Header added. It states that INR 480,000 was paid on 28 March 2026."
    v2_changed = "It states that INR 480,000 was paid on 30 March 2026."

    entry = ledger.record(
        citation_id="cit-pay",
        tenant_id="alpha",
        document_id="alpha-reply",
        version_id="v1",
        evidence_owner="alpha",
        offset_start=0,
        offset_end=len(v1_text),
        claim_text="INR 480,000 paid on 28 March 2026.",
        quoted_text=v1_text,
    )

    r_same_ver = ledger.check_drift(entry, active_tenant="alpha", latest_version_id="v1", latest_document_text=v1_text)
    assert r_same_ver.status == "VERIFIED"

    r_stale = ledger.check_drift(entry, active_tenant="alpha", latest_version_id="v2", latest_document_text=v2_same)
    assert r_stale.status == "STALE_VERSION_TEXT_UNCHANGED"

    r_drifted = ledger.check_drift(entry, active_tenant="alpha", latest_version_id="v2", latest_document_text=v2_changed)
    assert r_drifted.status == "DRIFTED_CONTENT_CHANGED"
    assert r_drifted.changed_dates == {"before": ["2026-03-28"], "after": ["2026-03-30"]}
    assert r_drifted.changed_amounts is None

    # Tenant beta cannot audit alpha's citation
    r_denied = ledger.check_drift(entry, active_tenant="beta", latest_version_id="v2", latest_document_text=v2_changed)
    assert r_denied.status == "ACCESS_DENIED"


def test_cross_tenant_record_rejected(tmp_path):
    ledger = CitationLedger(tmp_path / "sec.jsonl")
    with pytest.raises(TenantAccessDeniedError):
        ledger.record(
            citation_id="cit-bad",
            tenant_id="beta",
            document_id="alpha-reply",
            version_id="v1",
            evidence_owner="alpha",
            offset_start=0,
            offset_end=10,
            claim_text="x",
            quoted_text="y",
        )
