"""Scalable retrieval: SQLite FTS5 BM25 + adaptive weighted RRF + Temporal Legal Graph."""

from lextrace.retrieval.adaptive_hybrid import QueryIntent, adaptive_rrf_fuse, analyze_query_intent
from lextrace.retrieval.fts5_store import SQLiteFTS5Store, build_fts5_query
from lextrace.retrieval.temporal_graph import (
    TemporalEdge,
    TemporalLegalGraph,
    is_edge_valid_as_of,
)

__all__ = [
    "QueryIntent",
    "SQLiteFTS5Store",
    "TemporalEdge",
    "TemporalLegalGraph",
    "adaptive_rrf_fuse",
    "analyze_query_intent",
    "build_fts5_query",
    "is_edge_valid_as_of",
]
