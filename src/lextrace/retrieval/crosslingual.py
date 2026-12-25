"""Novelty #9: Bilingual (Hindi <-> English) Cross-Lingual Legal Retrieval.

Combines two complementary cross-lingual bridges:
  1. Zero-latency Hindi->English statutory lexicon & digit bridge so Hindi queries
     (e.g., 'धारा ७४ में शास्ति और क्षतिपूर्ति') immediately hit English Supreme Court
     judgments inside SQLite FTS5 BM25.
  2. Optional multilingual dense encoder ('intfloat/multilingual-e5-small') using
     standard E5 'query:'/'passage:' prefixes for semantic cross-lingual recall.
"""
from __future__ import annotations

import re
from typing import Any

from lextrace.ingestion.normalizer import normalize_legal_text

# Core Hindi -> English Indian legal terminology bridge (zero-latency offline FTS5 expansion)
HI_TO_EN_LEGAL_TERMS: dict[str, str] = {
    "संविदा": "contract",
    "अनुबंध": "contract agreement",
    "धारा": "section",
    "अनुच्छेद": "article",
    "शास्ति": "penalty",
    "जुर्माना": "penalty",
    "क्षतिपूर्ति": "compensation damages",
    "हर्जाना": "damages",
    "भंग": "breach",
    "मध्यस्थता": "arbitration",
    "विवाचन": "arbitration",
    "भुगतान": "payment",
    "चालान": "invoice",
    "राशि": "amount",
    "तारीख": "date",
    "तिथि": "date",
    "समय-सीमा": "limitation",
    "सीमा": "limitation",
    "कालबाधित": "time-barred",
    "असंभवता": "impossibility",
    "निराशा": "frustration",
    "अदालत": "court",
    "न्यायालय": "court",
    "दावा": "claim",
    "निर्णय": "judgment decision",
    "अधिनियम": "act statute",
    "नहीं": "not",
    "पूर्ण": "full final",
    "आंशिक": "partial",
    "बकाया": "unpaid dues",
}

DEFAULT_MULTILINGUAL_MODEL = "intfloat/multilingual-e5-small"


def detect_script_language(text: str) -> str:
    """Classify text script as 'hi', 'en', or 'mixed' using Devanagari character ratio."""
    alpha_chars = [ch for ch in text if ch.isalpha() or ("\u0900" <= ch <= "\u097f")]
    if not alpha_chars:
        return "en"
    deva = sum(1 for ch in alpha_chars if "\u0900" <= ch <= "\u097f")
    ratio = deva / len(alpha_chars)
    if ratio >= 0.60:
        return "hi"
    if ratio >= 0.15:
        return "mixed"
    return "en"


def expand_bilingual_query(query: str) -> dict[str, Any]:
    """Normalize Devanagari digits/punctuation and bridge Hindi legal terms into English."""
    normalized = normalize_legal_text(query)
    lang = detect_script_language(normalized)
    matched_en: list[str] = []
    seen: set[str] = set()

    if lang in ("hi", "mixed"):
        for hi_term, en_equiv in HI_TO_EN_LEGAL_TERMS.items():
            if hi_term in normalized and en_equiv not in seen:
                seen.add(en_equiv)
                matched_en.append(en_equiv)

    bridged_query = f"{normalized} {' '.join(matched_en)}".strip() if matched_en else normalized
    # Clean up common 'section 74' adjacency when Hindi 'धारा 74' is matched
    bridged_query = re.sub(r"\s+", " ", bridged_query)
    return {
        "original_query": query,
        "normalized_query": normalized,
        "detected_language": lang,
        "added_english_terms": matched_en,
        "bridged_query": bridged_query,
    }


def load_multilingual_encoder(model_name: str = DEFAULT_MULTILINGUAL_MODEL):
    """Lazy-load a multilingual E5/BGE sentence encoder for Hindi <-> English dense search."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)

    def _encode_queries(queries: list[str]):
        prefixed = [f"query: {q}" for q in queries]
        return model.encode(prefixed, normalize_embeddings=True, convert_to_numpy=True)

    def _encode_passages(passages: list[str]):
        prefixed = [f"passage: {p}" for p in passages]
        return model.encode(prefixed, normalize_embeddings=True, convert_to_numpy=True)

    return _encode_queries, _encode_passages
