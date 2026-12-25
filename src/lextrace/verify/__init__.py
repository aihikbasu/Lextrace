"""Hybrid NLI + symbolic legal claim verification and cryptographic citation ledger."""

from lextrace.verify.citation_ledger import (
    CitationEntry,
    CitationLedger,
    DriftReport,
)
from lextrace.verify.hybrid_verifier import (
    HybridClaimVerifier,
    VerificationResult,
    load_default_nli_scorer,
)
from lextrace.verify.symbolic import (
    SymbolicCheckOutput,
    extract_amounts_canonical,
    extract_dates_iso,
    run_symbolic_checks,
)

__all__ = [
    "CitationEntry",
    "CitationLedger",
    "DriftReport",
    "HybridClaimVerifier",
    "SymbolicCheckOutput",
    "VerificationResult",
    "extract_amounts_canonical",
    "extract_dates_iso",
    "load_default_nli_scorer",
    "run_symbolic_checks",
]
