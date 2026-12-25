"""Unit tests for SQLite FTS5 BM25 store and query-aware adaptive weighted RRF."""
from lextrace.retrieval import (
    SQLiteFTS5Store,
    adaptive_rrf_fuse,
    analyze_query_intent,
)


def test_query_intent_classification():
    cit = analyze_query_intent("What limit does Section 74 place on compensation for a penalty?")
    assert cit.mode == "citation_heavy"
    assert cit.sparse_weight > cit.dense_weight

    bal = analyze_query_intent("When is a contractor barred by a penalty clause?")
    assert bal.mode == "balanced"
    assert bal.sparse_weight > bal.dense_weight

    con = analyze_query_intent("How do parties usually handle disagreements over work quality?")
    assert con.mode == "conceptual"
    assert con.dense_weight > con.sparse_weight


def test_adaptive_rrf_promotes_sparse_hit_on_citation_query():
    query = "What does Section 74 of the Contract Act say about penalty?"
    sparse = [
        {"chunk_id": "statute::c1", "document_id": "statute", "text": "Section 74 penalty"},
        {"chunk_id": "other::c1", "document_id": "other", "text": "general"},
    ]
    dense = [
        {"chunk_id": "other::c1", "document_id": "other", "text": "general"},
        {"chunk_id": "statute::c1", "document_id": "statute", "text": "Section 74 penalty"},
    ]
    fused, intent = adaptive_rrf_fuse(query, sparse, dense, top_k=2)
    assert intent.mode == "citation_heavy"
    assert fused[0]["chunk_id"] == "statute::c1"


def test_fts5_store_indexes_filters_and_isolates_tenants(tmp_path):
    store = SQLiteFTS5Store(tmp_path / "test.db")
    chunks = [
        {
            "chunk_id": "pub::c0",
            "document_id": "statute-contract",
            "tenant_id": "public_corpus",
            "document_type": "statutory_extract",
            "court": None,
            "decision_date": None,
            "offset_start": 0,
            "offset_end": 60,
            "text": "Section 74 reasonable compensation not exceeding the penalty.",
        },
        {
            "chunk_id": "alpha::c0",
            "document_id": "alpha-claim",
            "tenant_id": "alpha",
            "document_type": "claim",
            "court": None,
            "decision_date": "2026-05-01",
            "offset_start": 0,
            "offset_end": 55,
            "text": "Invoice INV-2026-101 penalty marker ALPHA-ONLY-901.",
        },
        {
            "chunk_id": "beta::c0",
            "document_id": "beta-note",
            "tenant_id": "beta",
            "document_type": "note",
            "court": None,
            "decision_date": "2026-05-02",
            "offset_start": 0,
            "offset_end": 40,
            "text": "Invoice INV-2026-101 remittance note.",
        },
    ]
    assert store.bulk_index(chunks) == 3

    # Tenant beta must NEVER see alpha's chunk
    beta_hits = store.search("INV-2026-101 penalty", active_tenant="beta", top_k=5)
    beta_ids = {h["chunk_id"] for h in beta_hits}
    assert "alpha::c0" not in beta_ids
    assert "beta::c0" in beta_ids

    # Null court/date metadata must NOT exclude statutory extract when filter is None
    stat_hits = store.search("Section 74 penalty", filters={"document_type": "statutory_extract"})
    assert len(stat_hits) == 1
    assert stat_hits[0]["document_id"] == "statute-contract"
    store.close()
