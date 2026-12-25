"""Scalable retrieval: SQLite FTS5 BM25 + query-aware adaptive weighted RRF."""

from lextrace.retrieval.adaptive_hybrid import QueryIntent, adaptive_rrf_fuse, analyze_query_intent
from lextrace.retrieval.fts5_store import SQLiteFTS5Store, build_fts5_query

__all__ = [
    "QueryIntent",
    "SQLiteFTS5Store",
    "adaptive_rrf_fuse",
    "analyze_query_intent",
    "build_fts5_query",
]
