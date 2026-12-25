"""Stage 1 symbolic legal claim checks: amounts, dates, attribution, scope & isolation.

Reuses Novelty #1's Devanagari/ASCII normalizer so '४,८०,०००' and '4,80,000' and '480,000'
all normalize to the exact same canonical integer value.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from lextrace.ingestion.normalizer import normalize_legal_text

_MONTH_MAP = {
    "jan": "01", "january": "01",
    "feb": "02", "february": "02",
    "mar": "03", "march": "03",
    "apr": "04", "april": "04",
    "may": "05",
    "jun": "06", "june": "06",
    "jul": "07", "july": "07",
    "aug": "08", "august": "08",
    "sep": "09", "sept": "09", "september": "09",
    "oct": "10", "october": "10",
    "nov": "11", "november": "11",
    "dec": "12", "december": "12",
}
_MONTH_NAMES = "|".join(sorted(_MONTH_MAP.keys(), key=len, reverse=True))

_AMOUNT_RE = re.compile(
    r"(?:INR|Rs\.?|₹)\s?([\d,]+(?:\.\d+)?)|([\d,]+(?:\.\d+)?)\s*(?:रुपये|rupees)",
    re.IGNORECASE,
)
_DATE_DMY_WORD_RE = re.compile(rf"\b(\d{{1,2}})\s+({_MONTH_NAMES})\s+(\d{{4}})\b", re.IGNORECASE)
_DATE_ISO_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_DATE_SLASH_RE = re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b")

_COURT_FINDING_RE = re.compile(r"\b(?:court|tribunal|judge)\s+(?:found|held|established|ruled)\b", re.IGNORECASE)
_PARTY_ASSERTION_RE = re.compile(
    r"\b(?:petitioner|respondent|claimant|plaintiff|defendant|party)\s+(?:says|states|asserts|alleges|claims)\b"
    r"|\bit\s+states\b",
    re.IGNORECASE,
)
_MISSING_DATE_RE = re.compile(
    r"\b(?:does|did)\s+not\s+state\s+(?:the\s+)?date\b|\bdate\s+(?:is\s+)?not\s+(?:stated|recorded|provided)\b|\bno\s+receipt\s+date\b",
    re.IGNORECASE,
)
_PARTY_AGREE_RE = re.compile(r"\bparties\s+agree\b|\bagreed\s+that\b", re.IGNORECASE)
_DISPUTE_RE = re.compile(r"\bdisputes?\b|\bdenies?\b|\bdenied\b|\brefutes?\b", re.IGNORECASE)


@dataclass(frozen=True)
class SymbolicCheckOutput:
    decided: bool
    decision: str | None  # "supported" | "unsupported" | None (defer to NLI)
    check_type: str
    reason: str
    confidence: float


def extract_amounts_canonical(text: str) -> set[float]:
    """Extract currency values as canonical floats (normalizes Devanagari & Indian commas)."""
    norm = normalize_legal_text(text)
    vals: set[float] = set()
    for m in _AMOUNT_RE.finditer(norm):
        raw_num = (m.group(1) or m.group(2) or "").replace(",", "")
        if raw_num:
            vals.add(float(raw_num))
    return vals


def extract_dates_iso(text: str) -> set[str]:
    """Extract dates from common legal formats into canonical ISO YYYY-MM-DD strings."""
    norm = normalize_legal_text(text)
    vals: set[str] = set()
    for d, mon, yr in _DATE_DMY_WORD_RE.findall(norm):
        vals.add(f"{yr}-{_MONTH_MAP[mon.lower()]}-{int(d):02d}")
    for yr, mo, d in _DATE_ISO_RE.findall(norm):
        vals.add(f"{yr}-{mo}-{d}")
    for d, mo, yr in _DATE_SLASH_RE.findall(norm):
        vals.add(f"{yr}-{int(mo):02d}-{int(d):02d}")
    return vals


def run_symbolic_checks(
    claim: str,
    evidence_text: str,
    *,
    evidence_owner: str = "private",
    private_parties: tuple[str, ...] = (),
) -> SymbolicCheckOutput:
    """Apply deterministic legal verification rules before calling neural NLI."""
    ev_flat = normalize_legal_text(evidence_text)
    cl_flat = normalize_legal_text(claim)

    # 1. Attribution mismatch: court finding vs party assertion
    if _COURT_FINDING_RE.search(cl_flat) and _PARTY_ASSERTION_RE.search(ev_flat):
        return SymbolicCheckOutput(
            True,
            "unsupported",
            "attribution_mismatch",
            "Claim asserts a court finding, but the cited passage records only a party assertion.",
            1.0,
        )

    # 2. Missing date denial
    claim_dates = extract_dates_iso(cl_flat)
    if claim_dates and _MISSING_DATE_RE.search(ev_flat):
        return SymbolicCheckOutput(
            True,
            "unsupported",
            "missing_information",
            f"Claim asserts date(s) {sorted(claim_dates)}, but the evidence explicitly omits the date.",
            1.0,
        )

    # 3. Direct agreement vs dispute contradiction
    if _PARTY_AGREE_RE.search(cl_flat) and _DISPUTE_RE.search(ev_flat):
        return SymbolicCheckOutput(
            True,
            "unsupported",
            "contradiction_disputed",
            "Claim asserts party agreement, but the cited passage explicitly disputes or denies it.",
            0.98,
        )

    # 4. Authority scope: public law cannot establish a private payment between named parties
    if evidence_owner == "public_corpus" and private_parties:
        ev_low = ev_flat.lower()
        mentioned = [p for p in private_parties if p.lower() in cl_flat.lower()]
        if mentioned and not any(p.lower() in ev_low for p in mentioned):
            return SymbolicCheckOutput(
                True,
                "unsupported",
                "authority_scope_mismatch",
                f"Public legal authority explains general law but does not mention private parties {mentioned}.",
                1.0,
            )

    # 5. Canonical currency mismatch
    claim_amounts = extract_amounts_canonical(cl_flat)
    ev_amounts = extract_amounts_canonical(ev_flat)
    if claim_amounts and not (claim_amounts <= ev_amounts):
        return SymbolicCheckOutput(
            True,
            "unsupported",
            "amount_mismatch",
            f"Amount mismatch: claim states {sorted(claim_amounts)}, evidence states {sorted(ev_amounts) or 'none'}.",
            1.0,
        )

    # 6. Canonical ISO date mismatch (catches v1 -> v2 counterfactual swaps)
    ev_dates = extract_dates_iso(ev_flat)
    if claim_dates and not (claim_dates <= ev_dates):
        return SymbolicCheckOutput(
            True,
            "unsupported",
            "date_mismatch",
            f"Date mismatch: claim states {sorted(claim_dates)}, evidence states {sorted(ev_dates) or 'none'}.",
            1.0,
        )

    # 7. Exact numeric + date match when claim explicitly references amounts
    if claim_amounts and (claim_amounts <= ev_amounts) and (not claim_dates or claim_dates <= ev_dates):
        return SymbolicCheckOutput(
            True,
            "supported",
            "symbolic_amount_date_match",
            "All stated amounts and dates match the cited passage after canonical normalization.",
            0.95,
        )

    # Otherwise defer semantic/paraphrase verification to Stage 2 Neural NLI
    return SymbolicCheckOutput(
        False,
        None,
        "defer_to_nli",
        "No deterministic contradiction or numeric match; deferring to semantic NLI verifier.",
        0.0,
    )
