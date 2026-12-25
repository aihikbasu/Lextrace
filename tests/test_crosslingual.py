"""Unit tests for Bilingual (Hindi <-> English) Cross-Lingual Retrieval."""
from lextrace.retrieval import (
    SQLiteFTS5Store,
    detect_script_language,
    expand_bilingual_query,
)


def test_script_language_detection():
    assert detect_script_language("What limit does Section 74 impose?") == "en"
    assert detect_script_language("धारा 74 के अंतर्गत शास्ति और क्षतिपूर्ति क्या है?") == "hi"
    assert detect_script_language("Section 74 में शास्ति penalty क्या है?") == "mixed"


def test_hindi_query_bridges_to_english_statutory_search(tmp_path):
    # Query in Hindi with Devanagari digits ('७४')
    hi_q = "संविदा अधिनियम की धारा ७४ में शास्ति और क्षतिपूर्ति की सीमा क्या है?"
    bridged = expand_bilingual_query(hi_q)
    assert bridged["detected_language"] == "hi"
    assert "74" in bridged["normalized_query"]
    assert "section" in bridged["bridged_query"]
    assert "penalty" in bridged["bridged_query"]
    assert "compensation damages" in bridged["bridged_query"]

    # Prove Hindi query finds an English statutory passage via SQLite FTS5!
    with SQLiteFTS5Store(tmp_path / "bilingual.db") as store:
        store.bulk_index(
            [
                {
                    "chunk_id": "stat::c74",
                    "document_id": "statute-contract-en",
                    "tenant_id": "public_corpus",
                    "offset_start": 0,
                    "offset_end": 90,
                    "text": "Section 74. Reasonable compensation not exceeding the penalty stipulated in the contract.",
                },
                {
                    "chunk_id": "other::c0",
                    "document_id": "unrelated",
                    "tenant_id": "public_corpus",
                    "offset_start": 0,
                    "offset_end": 50,
                    "text": "General procedure for adjournment of civil appeals.",
                },
            ]
        )
        hits = store.search(bridged["bridged_query"], top_k=2)
        assert hits[0]["document_id"] == "statute-contract-en"
