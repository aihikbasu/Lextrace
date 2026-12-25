"""Unit tests for SQLite FTS5 BM25 store v2 and query-aware adaptive weighted RRF v2."""
from lextrace.retrieval import (
    SQLiteFTS5Store,
    adaptive_rrf_fuse,
    analyze_query_intent,
    build_fts5_query,
)


def test_query_intent_classification_uses_density():
    cit = analyze_query_intent("What limit does Section 74 place on compensation for a penalty?")
    assert cit.mode == "citation_heavy"
    assert cit.sparse_weight > cit.dense_weight

    # Long petition-derived natural-language query should NOT be forced into citation_heavy
    long_q = (
        "From the uploaded petition, find relevant law about a disputed no-dues certificate "
        "or full-and-final settlement and claiming unpaid balance, including material "
        "supporting and limiting further claims."
    )
    long_intent = analyze_query_intent(long_q)
    assert long_intent.mode == "balanced"

    con = analyze_query_intent("How do parties usually handle disagreements over work quality?")
    assert con.mode == "conceptual"
    assert con.dense_weight > con.sparse_weight


def test_fts5_query_expands_hyphenated_and_statutory_phrases():
    q = "Refusing arbitration where claims are ex facie time-barred under Section 74?"
    fts_q = build_fts5_query(q)
    assert '"section 74"' in fts_q
    assert '"ex facie"' in fts_q
    assert '"time barred"' in fts_q
    assert '"timebarred"' in fts_q


def test_fts5_incremental_insert_and_context_manager(tmp_path):
    db = tmp_path / "inc.db"
    with SQLiteFTS5Store(db) as store:
        assert store.bulk_index(
            [
                {
                    "chunk_id": "d1::c0",
                    "document_id": "d1",
                    "tenant_id": "public_corpus",
                    "offset_start": 0,
                    "offset_end": 20,
                    "text": "First chunk text.",
                    "decision_date": None,
                }
            ],
            clear=True,
        ) == 1
        # Append without clear=True must NOT collide on chunk_idx
        assert store.bulk_index(
            [
                {
                    "chunk_id": "d2::c0",
                    "document_id": "d2",
                    "tenant_id": "public_corpus",
                    "offset_start": 0,
                    "offset_end": 30,
                    "text": "Second chunk ex facie timebarred.",
                    "decision_date": "2020-01-01",
                }
            ],
            clear=False,
        ) == 1
        assert store.count_null_dates() == 1
        hits = store.search("time-barred", top_k=5)
        assert [h["document_id"] for h in hits] == ["d2"]


def test_score_blended_fusion_respects_alpha():
    query = "Section 74 penalty"
    sparse = [
        {"chunk_id": "a", "document_id": "a", "score": 25.0, "text": "Section 74 exact"},
        {"chunk_id": "b", "document_id": "b", "score": 2.0, "text": "weak"},
    ]
    dense = [
        {"chunk_id": "b", "document_id": "b", "score": 0.45, "text": "weak"},
        {"chunk_id": "a", "document_id": "a", "score": 0.44, "text": "Section 74 exact"},
    ]
    fused, _ = adaptive_rrf_fuse(query, sparse, dense, top_k=2, score_blend_alpha=0.4)
    assert fused[0]["chunk_id"] == "a"
    assert fused[0]["score_blend_alpha"] == 0.4
