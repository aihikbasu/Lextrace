"""Unit tests for the FastAPI microservice endpoints."""
import pytest


def test_api_health_normalize_verify_and_redteam():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from lextrace.api.server import app

    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_norm = client.post("/v1/normalize", json={"text": "कुल राशि ४,८०,००० रुपये|", "language": "hi"})
    assert r_norm.status_code == 200
    assert "4,80,000" in r_norm.json()["normalized_text"]

    # Missing tenant header -> 400
    r_missing = client.post("/v1/verify", json={"claim": "x", "evidence_text": "y", "evidence_owner": "alpha"})
    assert r_missing.status_code == 400

    # Cross-tenant block -> zero leaked text
    r_block = client.post(
        "/v1/verify",
        headers={"X-Tenant-ID": "beta"},
        json={"claim": "Paid INR 100.", "evidence_text": "SECRET-ALPHA", "evidence_owner": "alpha"},
    )
    assert r_block.status_code == 200
    assert r_block.json()["decision"] == "unsupported"
    assert r_block.json()["exposed_text"] is None

    # Red-team endpoint
    r_rt = client.post("/v1/redteam")
    assert r_rt.status_code == 200
    assert r_rt.json()["false_acceptance_rate"] == 0.0
    assert r_rt.json()["leak_violations"] == 0
