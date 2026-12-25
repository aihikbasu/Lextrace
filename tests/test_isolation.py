"""Unit tests for strict multi-tenant isolation and scoped caching."""
import pytest

from lextrace.isolation import (
    TenantAccessDeniedError,
    check_tenant_access,
    filter_for_tenant,
    read_scoped_cache,
    write_scoped_cache,
)


def test_public_and_same_tenant_allowed():
    assert check_tenant_access("alpha", "public_corpus", "statute-contract") is True
    assert check_tenant_access("alpha", "alpha", "alpha/claim.pdf") is True


def test_cross_tenant_blocked():
    with pytest.raises(TenantAccessDeniedError):
        check_tenant_access("beta", "alpha", "alpha/review_meeting.txt")


def test_filter_for_tenant_excludes_other_tenant():
    recs = [
        {"id": "pub-1", "scope": "public_corpus"},
        {"id": "a-1", "tenant_id": "alpha"},
        {"id": "b-1", "tenant_id": "beta"},
    ]
    out_b = [r["id"] for r in filter_for_tenant(recs, "beta")]
    assert out_b == ["pub-1", "b-1"]


def test_scoped_cache_isolates_tenants_and_versions(tmp_path, monkeypatch):
    import lextrace.isolation as iso

    monkeypatch.setattr(iso, "CACHE_DIR", tmp_path)
    key = {"query": "invoice total"}
    write_scoped_cache("search", "alpha", key, {"marker": "ALPHA-ONLY-901"}, version_tag="v1")

    assert read_scoped_cache("search", "alpha", key, version_tag="v1") == {"marker": "ALPHA-ONLY-901"}
    assert read_scoped_cache("search", "beta", key, version_tag="v1") is None
    assert read_scoped_cache("search", "alpha", key, version_tag="v2") is None
