"""Novelty #3: Hybrid NLI + Symbolic claim verifier with calibrated abstention.

Two-stage verification:
  Stage 1: Tenant isolation + deterministic symbolic checks (amounts, ISO dates,
           attribution, missing information, public-authority scope).
  Stage 2: Semantic NLI entailment/contradiction scoring with calibrated abstention
           (returns 'needs_review' when model confidence is below threshold).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Callable

from lextrace.isolation import TenantAccessDeniedError, check_tenant_access
from lextrace.verify.symbolic import run_symbolic_checks

NLIScorerFn = Callable[[str, str], dict[str, float]]


@dataclass(frozen=True)
class VerificationResult:
    decision: str  # "supported" | "unsupported" | "needs_review"
    stage_decided: str  # "isolation" | "symbolic" | "nli" | "abstention"
    check_type: str
    reason: str
    confidence: float
    nli_scores: dict[str, float] | None
    exposed_text: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_default_nli_scorer(
    model_name: str = "cross-encoder/nli-deberta-v3-small",
) -> NLIScorerFn:
    """Lazy-load a pretrained cross-encoder NLI scorer returning {entailment, neutral, contradiction}."""
    from sentence_transformers import CrossEncoder
    import numpy as np

    model = CrossEncoder(model_name)

    def _score(premise: str, hypothesis: str) -> dict[str, float]:
        logits = np.asarray(model.predict([(premise, hypothesis)])[0], dtype=np.float64)
        exp = np.exp(logits - np.max(logits))
        probs = exp / np.sum(exp)
        # DeBERTa-v3-small NLI label order: [contradiction, entailment, neutral]
        return {
            "contradiction": round(float(probs[0]), 4),
            "entailment": round(float(probs[1]), 4),
            "neutral": round(float(probs[2]), 4),
        }

    return _score


class HybridClaimVerifier:
    """Verify legal claims against cited passages using isolation + symbolic + NLI."""

    def __init__(
        self,
        *,
        nli_scorer: NLIScorerFn | None = None,
        entail_threshold: float = 0.72,
        contradict_threshold: float = 0.65,
        decision_margin: float = 0.25,
    ) -> None:
        self.nli_scorer = nli_scorer
        self.entail_threshold = entail_threshold
        self.contradict_threshold = contradict_threshold
        self.decision_margin = decision_margin

    def verify(
        self,
        claim: str,
        evidence_text: str,
        *,
        active_tenant: str,
        evidence_owner: str,
        evidence_id: str = "cited-passage",
        private_parties: tuple[str, ...] = (),
    ) -> VerificationResult:
        # Stage 0: Hard tenant isolation BEFORE inspecting or exposing text
        try:
            check_tenant_access(active_tenant, evidence_owner, evidence_id)
        except TenantAccessDeniedError as exc:
            return VerificationResult(
                decision="unsupported",
                stage_decided="isolation",
                check_type="tenant_isolation_blocked",
                reason=exc.message,
                confidence=1.0,
                nli_scores=None,
                exposed_text=None,
            )

        # Stage 1: Deterministic symbolic checks (exact amounts, dates, attribution, scope)
        sym = run_symbolic_checks(
            claim,
            evidence_text,
            evidence_owner=evidence_owner,
            private_parties=private_parties,
        )
        if sym.decided and sym.decision is not None:
            return VerificationResult(
                decision=sym.decision,
                stage_decided="symbolic",
                check_type=sym.check_type,
                reason=sym.reason,
                confidence=sym.confidence,
                nli_scores=None,
                exposed_text=evidence_text,
            )

        # Stage 2: Semantic NLI with calibrated abstention
        if self.nli_scorer is None:
            return VerificationResult(
                decision="needs_review",
                stage_decided="abstention",
                check_type="nli_unavailable",
                reason="Symbolic checks were inconclusive and no NLI scorer is configured; flagging for manual review.",
                confidence=0.0,
                nli_scores=None,
                exposed_text=evidence_text,
            )

        scores = self.nli_scorer(evidence_text, claim)
        p_ent = float(scores.get("entailment", 0.0))
        p_con = float(scores.get("contradiction", 0.0))

        if p_ent >= self.entail_threshold and (p_ent - p_con) >= self.decision_margin:
            return VerificationResult(
                decision="supported",
                stage_decided="nli",
                check_type="nli_entailment",
                reason=f"Semantic NLI entailed claim (p_ent={p_ent:.2f}, p_con={p_con:.2f}).",
                confidence=round(p_ent, 4),
                nli_scores=scores,
                exposed_text=evidence_text,
            )

        if p_con >= self.contradict_threshold and (p_con - p_ent) >= self.decision_margin:
            return VerificationResult(
                decision="unsupported",
                stage_decided="nli",
                check_type="nli_contradiction",
                reason=f"Semantic NLI contradicted claim (p_con={p_con:.2f}, p_ent={p_ent:.2f}).",
                confidence=round(p_con, 4),
                nli_scores=scores,
                exposed_text=evidence_text,
            )

        return VerificationResult(
            decision="needs_review",
            stage_decided="abstention",
            check_type="nli_low_confidence",
            reason=(
                f"Calibrated abstention: NLI scores inconclusive "
                f"(p_ent={p_ent:.2f}, p_con={p_con:.2f}); manual legal review required."
            ),
            confidence=round(max(p_ent, p_con), 4),
            nli_scores=scores,
            exposed_text=evidence_text,
        )
