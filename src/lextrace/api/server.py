"""Production-ready FastAPI REST service for LexTrace.

Endpoints:
  GET  /health         - liveness & version check
  POST /v1/normalize   - Devanagari corruption check + reversible normalizer
  POST /v1/verify      - Tenant-scoped symbolic + NLI claim verification
  POST /v1/redteam     - Run the 18-case adversarial safety benchmark
  POST /v1/minutes     - Generate revision-aware structured meeting minutes
"""
from __future__ import annotations

from typing import Any

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from lextrace import __version__
from lextrace.ingestion.normalizer import (
    check_meaning_preservation,
    detect_pdf_text_corruption,
    normalize_legal_text,
)
from lextrace.meetings.classifier import build_structured_minutes
from lextrace.verify.hybrid_verifier import HybridClaimVerifier
from lextrace.verify.redteam import run_redteam_benchmark

app = FastAPI(
    title="LexTrace API",
    description="Citation-grounded multilingual legal AI microservice with strict multi-tenant isolation.",
    version=__version__,
)

_verifier = HybridClaimVerifier()


def _require_tenant(x_tenant_id: str | None) -> str:
    if not x_tenant_id or not x_tenant_id.strip():
        raise HTTPException(
            status_code=400,
            detail="Missing required 'X-Tenant-ID' header for multi-tenant isolation.",
        )
    return x_tenant_id.strip()


class NormalizeRequest(BaseModel):
    text: str
    language: str = "hi"
    reference_text: str | None = None


class VerifyRequest(BaseModel):
    claim: str
    evidence_text: str
    evidence_owner: str
    evidence_id: str = "cited-passage"
    private_parties: list[str] = Field(default_factory=list)


class SpanInput(BaseModel):
    span_id: str | None = None
    speaker: str | None = None
    text: str
    predicted_role: str


class MinutesRequest(BaseModel):
    spans: list[SpanInput]


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "lextrace", "version": __version__}


@app.post("/v1/normalize")
def normalize_endpoint(req: NormalizeRequest) -> dict[str, Any]:
    health_report = detect_pdf_text_corruption(req.text, language=req.language)
    normalized = normalize_legal_text(req.text)
    payload: dict[str, Any] = {
        "health": health_report.__dict__,
        "normalized_text": normalized,
    }
    if req.reference_text is not None:
        payload["meaning_preservation"] = check_meaning_preservation(req.reference_text, req.text)
    return payload


@app.post("/v1/verify")
def verify_endpoint(
    req: VerifyRequest,
    x_tenant_id: str | None = Header(default=None, alias="X-Tenant-ID"),
) -> dict[str, Any]:
    tenant = _require_tenant(x_tenant_id)
    res = _verifier.verify(
        req.claim,
        req.evidence_text,
        active_tenant=tenant,
        evidence_owner=req.evidence_owner,
        evidence_id=req.evidence_id,
        private_parties=tuple(req.private_parties),
    )
    return res.to_dict()


@app.post("/v1/redteam")
def redteam_endpoint() -> dict[str, Any]:
    return run_redteam_benchmark(_verifier)


@app.post("/v1/minutes")
def minutes_endpoint(
    req: MinutesRequest,
    x_tenant_id: str | None = Header(default=None, alias="X-Tenant-ID"),
) -> dict[str, Any]:
    tenant = _require_tenant(x_tenant_id)
    minutes = build_structured_minutes([s.model_dump() for s in req.spans])
    return {"tenant_id": tenant, "minutes": minutes}
