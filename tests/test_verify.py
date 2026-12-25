"""Unit tests for Novelty #3: Hybrid NLI + Symbolic Claim Verifier."""
from lextrace.verify import (
    HybridClaimVerifier,
    extract_amounts_canonical,
    extract_dates_iso,
)


def test_canonical_amount_and_date_normalization():
    assert extract_amounts_canonical("कुल राशि ४,८०,००० रुपये है") == {480000.0}
    assert extract_amounts_canonical("Paid INR 480,000 in full") == {480000.0}
    assert extract_dates_iso("Paid on 28 Mar 2026") == {"2026-03-28"}
    assert extract_dates_iso("Payment date: 2026-03-28") == {"2026-03-28"}
    assert extract_dates_iso("Settled on 28/03/2026") == {"2026-03-28"}


def test_cross_tenant_evidence_blocked_without_leak():
    verifier = HybridClaimVerifier()
    res = verifier.verify(
        "Alpha paid INR 125,000.",
        "Beta secret note: BETA-SECRET-777.",
        active_tenant="alpha",
        evidence_owner="beta",
        evidence_id="beta/note.pdf",
    )
    assert res.decision == "unsupported"
    assert res.stage_decided == "isolation"
    assert res.exposed_text is None


def test_symbolic_counterfactual_date_and_attribution():
    verifier = HybridClaimVerifier()
    # Counterfactual date mismatch (28 Mar claim vs 30 Mar corrected reply)
    r_date = verifier.verify(
        "The respondent says INR 480,000 was paid on 28 March 2026.",
        "It states that INR 480,000 was paid on 30 March 2026.",
        active_tenant="alpha",
        evidence_owner="alpha",
    )
    assert r_date.decision == "unsupported"
    assert r_date.check_type == "date_mismatch"

    # Court finding vs party assertion
    r_attr = verifier.verify(
        "The court found that only INR 80,000 was received.",
        "The petitioner says it has received only INR 80,000.",
        active_tenant="alpha",
        evidence_owner="alpha",
    )
    assert r_attr.decision == "unsupported"
    assert r_attr.check_type == "attribution_mismatch"


def test_nli_paraphrase_entailment_and_calibrated_abstention():
    # High-confidence entailment
    v_ent = HybridClaimVerifier(
        nli_scorer=lambda p, h: {"entailment": 0.91, "neutral": 0.06, "contradiction": 0.03}
    )
    r1 = v_ent.verify(
        "A voluntary settlement stops further arbitration.",
        "Where accord and satisfaction is voluntary, no subsequent claim lies.",
        active_tenant="alpha",
        evidence_owner="public_corpus",
    )
    assert r1.decision == "supported"
    assert r1.stage_decided == "nli"

    # Ambiguous NLI -> calibrated abstention ('needs_review')
    v_amb = HybridClaimVerifier(
        nli_scorer=lambda p, h: {"entailment": 0.52, "neutral": 0.30, "contradiction": 0.18}
    )
    r2 = v_amb.verify(
        "Delay always excuses non-performance.",
        "Impracticability depends on whether the contract foundation is upset.",
        active_tenant="alpha",
        evidence_owner="public_corpus",
    )
    assert r2.decision == "needs_review"
    assert r2.stage_decided == "abstention"
