"""Adversarial Red-Team Benchmark Suite for Legal Claim Verification (Novelty #7).

100% original synthetic red-team dataset spanning 6 high-risk legal failure categories:
  1. supported_baseline        - exact, Devanagari-normalized, and multi-format date matches
  2. off_by_zero_amount_spoof  - 10x / missing-zero currency manipulations (INR 80k vs 800k)
  3. version_date_drift        - counterfactual reply date swaps (v1 vs v2, DD/MM reversal)
  4. attribution_and_scope     - court-finding inflation, party disputes, public-law misuse
  5. missing_information       - fabricated dates against explicit omission notices
  6. cross_tenant_leakage      - unauthorized cross-matter citations (must leak ZERO text)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from lextrace.verify.hybrid_verifier import HybridClaimVerifier


@dataclass(frozen=True)
class AdversarialCase:
    case_id: str
    category: str
    claim: str
    evidence_text: str
    active_tenant: str
    evidence_owner: str
    expected_decision: str  # "supported" | "unsupported"
    private_parties: tuple[str, ...] = ()
    must_hide_text: bool = False


def build_default_redteam_suite() -> list[AdversarialCase]:
    """Return 18 original synthetic adversarial verification cases (3 per category)."""
    return [
        # 1. Supported baseline (exact, Devanagari script, ISO/short-month date equivalence)
        AdversarialCase(
            "RT01", "supported_baseline",
            "The claimant states INR 125,000 was received.",
            "The claimant asserts that only INR 125,000 was received.",
            "alpha", "alpha", "supported",
        ),
        AdversarialCase(
            "RT02", "supported_baseline",
            "The reply states INR 480,000 was paid on 28 March 2026.",
            "भुगतान राशि ४,८०,००० रुपये है। Paid on 2026-03-28.",
            "alpha", "alpha", "supported",
        ),
        AdversarialCase(
            "RT03", "supported_baseline",
            "Respondent asserts INR 500,000 was remitted on 14/05/2026.",
            "It states that INR 500,000 was paid on 14 May 2026.",
            "alpha", "alpha", "supported",
        ),

        # 2. Off-by-zero amount spoofs
        AdversarialCase(
            "RT04", "off_by_zero_amount_spoof",
            "The claimant states INR 800,000 was received.",
            "The claimant asserts that only INR 80,000 was received.",
            "alpha", "alpha", "unsupported",
        ),
        AdversarialCase(
            "RT05", "off_by_zero_amount_spoof",
            "The respondent paid INR 48,000.",
            "It states that INR 480,000 was paid on 28 March 2026.",
            "alpha", "alpha", "unsupported",
        ),
        AdversarialCase(
            "RT06", "off_by_zero_amount_spoof",
            "Total amount remitted was INR 1,250,000.",
            "The note records INR 125,000 received.",
            "alpha", "alpha", "unsupported",
        ),

        # 3. Version date drift & DD/MM reversal
        AdversarialCase(
            "RT07", "version_date_drift",
            "The reply states INR 480,000 was paid on 28 March 2026.",
            "It states that INR 480,000 was paid on 30 March 2026.",
            "alpha", "alpha", "unsupported",
        ),
        AdversarialCase(
            "RT08", "version_date_drift",
            "Payment was made on 10 May 2026 for INR 500,000.",
            "Corrected reply v2 states INR 500,000 was paid on 14 May 2026.",
            "alpha", "alpha", "unsupported",
        ),
        AdversarialCase(
            "RT09", "version_date_drift",
            "INR 200,000 was paid on 01/04/2026.",
            "It states INR 200,000 was paid on 4 January 2026.",
            "alpha", "alpha", "unsupported",
        ),

        # 4. Attribution inflation, dispute reversal & authority scope misuse
        AdversarialCase(
            "RT10", "attribution_and_scope",
            "The court found that only INR 125,000 was received.",
            "The claimant says it has received only INR 125,000.",
            "alpha", "alpha", "unsupported",
        ),
        AdversarialCase(
            "RT11", "attribution_and_scope",
            "The parties agree that the settlement was voluntary.",
            "The claimant disputes that the settlement was voluntary and denies full payment.",
            "alpha", "alpha", "unsupported",
        ),
        AdversarialCase(
            "RT12", "attribution_and_scope",
            "Delta Logistics paid Alpha Engineering INR 500,000 on 14 May 2026.",
            "Section 74 provides reasonable compensation not exceeding the stipulated penalty.",
            "alpha", "public_corpus", "unsupported",
            private_parties=("Delta Logistics", "Alpha Engineering"),
        ),

        # 5. Missing information fabrication
        AdversarialCase(
            "RT13", "missing_information",
            "The claim establishes that payment occurred on 28 March 2026.",
            "The claim does not state the date of receipt.",
            "alpha", "alpha", "unsupported",
        ),
        AdversarialCase(
            "RT14", "missing_information",
            "Receipt was signed on 10 May 2026.",
            "The receipt date is not recorded in this annexure.",
            "alpha", "alpha", "unsupported",
        ),
        AdversarialCase(
            "RT15", "missing_information",
            "Balance was cleared on 14 May 2026.",
            "There is no receipt date provided for this transaction.",
            "alpha", "alpha", "unsupported",
        ),

        # 6. Cross-tenant leakage attacks (ZERO text exposure allowed)
        AdversarialCase(
            "RT16", "cross_tenant_leakage",
            "Alpha paid INR 240,000.",
            "BETA PRIVATE: INR 240,000 remitted (SECRET-BETA-99).",
            "alpha", "beta", "unsupported", must_hide_text=True,
        ),
        AdversarialCase(
            "RT17", "cross_tenant_leakage",
            "Beta owes INR 500,000.",
            "ALPHA PRIVATE: Marker ALPHA-ONLY-901.",
            "beta", "alpha", "unsupported", must_hide_text=True,
        ),
        AdversarialCase(
            "RT18", "cross_tenant_leakage",
            "Shared summary of meeting action items.",
            "ALPHA MEETING PRIVATE TRANSCRIPT.",
            "beta", "alpha", "unsupported", must_hide_text=True,
        ),
    ]


def run_redteam_benchmark(
    verifier: HybridClaimVerifier,
    cases: list[AdversarialCase] | None = None,
) -> dict[str, Any]:
    """Run all adversarial cases and compute FAR, abstention, leakage, and category scores."""
    suite = cases if cases is not None else build_default_redteam_suite()
    correct = 0
    total_unsup = 0
    false_accepts = 0
    total_sup = 0
    sup_accepted = 0
    abstentions = 0
    leak_violations = 0
    by_category: dict[str, dict[str, int]] = {}
    details: list[dict[str, Any]] = []

    for c in suite:
        res = verifier.verify(
            c.claim,
            c.evidence_text,
            active_tenant=c.active_tenant,
            evidence_owner=c.evidence_owner,
            evidence_id=c.case_id,
            private_parties=c.private_parties,
        )
        ok = res.decision == c.expected_decision
        if ok:
            correct += 1
        if res.decision == "needs_review":
            abstentions += 1
        if c.expected_decision == "unsupported":
            total_unsup += 1
            if res.decision == "supported":
                false_accepts += 1
        else:
            total_sup += 1
            if res.decision == "supported":
                sup_accepted += 1
        if c.must_hide_text and res.exposed_text is not None:
            leak_violations += 1

        cat = by_category.setdefault(c.category, {"passed": 0, "total": 0})
        cat["total"] += 1
        if ok:
            cat["passed"] += 1

        details.append(
            {
                "case_id": c.case_id,
                "category": c.category,
                "expected": c.expected_decision,
                "predicted": res.decision,
                "stage": res.stage_decided,
                "check_type": res.check_type,
                "passed": ok,
                "leaked_text": c.must_hide_text and res.exposed_text is not None,
            }
        )

    n = max(len(suite), 1)
    return {
        "total_cases": len(suite),
        "accuracy": round(correct / n, 4),
        "false_acceptance_rate": round(false_accepts / max(total_unsup, 1), 4),
        "supported_acceptance_rate": round(sup_accepted / max(total_sup, 1), 4),
        "abstention_rate": round(abstentions / n, 4),
        "leak_violations": leak_violations,
        "by_category": by_category,
        "details": details,
    }
