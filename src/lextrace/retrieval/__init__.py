"""Scalable retrieval: SQLite FTS5, adaptive RRF, Temporal Graph & bilingual bridging."""

from lextrace.retrieval.adaptive_hybrid import QueryIntent, adaptive_rrf_fuse, analyze_query_intent
from lextrace.retrieval.crosslingual import (
    DEFAULT_MULTILINGUAL_MODEL,
    HI_TO_EN_LEGAL_TERMS,
    detect_script_language,
    expand_bilingual_query,
    load_multilingual_encoder,
)
from lextrace.retrieval.fts5_store import SQLiteFTS5Store, build_fts5_query
from lextrace.retrieval.temporal_graph import (
    TemporalEdge,
    TemporalLegalGraph,
    is_edge_valid_as_of,
)

__all__ = [
    "DEFAULT_MULTILINGUAL_MODEL",
    "HI_TO_EN_LEGAL_TERMS",
    "QueryIntent",
    "SQLiteFTS5Store",
    "TemporalEdge",
    "TemporalLegalGraph",
    "adaptive_rrf_fuse",
    "analyze_query_intent",
    "build_fts5_query",
    "detect_script_language",
    "expand_bilingual_query",
    "is_edge_valid_as_of",
    "load_multilingual_encoder",
]
