"""Scalable SQLite FTS5 inverted-index sparse retriever with metadata & tenant filtering.

Replaces in-memory Python BM25Okapi pickles with disk-backed SQLite FTS5 BM25 search,
dramatically reducing RAM footprint and startup time while enforcing hard tenant
and metadata filters directly in SQL.
"""
from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any

from lextrace.config import PUBLIC_SCOPE

_STOPWORDS = {
    "the", "a", "an", "of", "to", "in", "for", "on", "with", "at", "by", "from",
    "is", "are", "was", "were", "be", "been", "being", "that", "this", "these",
    "those", "as", "or", "and", "it", "its", "if", "when", "where", "which",
    "what", "who", "how", "does", "do", "did", "can", "may", "must", "shall",
    "not", "no", "into", "than", "then", "any", "such", "under", "about", "has",
    "have", "had", "there", "their", "they", "them", "he", "him", "his", "but",
}
_TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)


def build_fts5_query(question: str) -> str:
    """Convert natural-language question into a safe FTS5 OR-query with legal stopword removal."""
    tokens = [t for t in _TOKEN_RE.findall(question.lower()) if t not in _STOPWORDS and len(t) > 1]
    # Deduplicate while preserving order
    seen: set[str] = set()
    uniq = []
    for t in tokens:
        if t not in seen:
            seen.add(t)
            uniq.append(t)
    if not uniq:
        return ""
    return " OR ".join(f'"{t}"' for t in uniq[:32])


class SQLiteFTS5Store:
    """Disk-backed FTS5 BM25 store with metadata and multi-tenant isolation."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS chunks (
                chunk_idx INTEGER PRIMARY KEY,
                chunk_id TEXT UNIQUE NOT NULL,
                document_id TEXT NOT NULL,
                tenant_id TEXT NOT NULL,
                document_type TEXT,
                court TEXT,
                decision_date TEXT,
                offset_start INTEGER NOT NULL,
                offset_end INTEGER NOT NULL,
                word_count INTEGER NOT NULL,
                text TEXT NOT NULL
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                text,
                content='chunks',
                content_rowid='chunk_idx',
                tokenize='porter unicode61'
            );

            CREATE INDEX IF NOT EXISTS idx_chunks_tenant ON chunks(tenant_id);
            CREATE INDEX IF NOT EXISTS idx_chunks_filter ON chunks(court, document_type, decision_date);
            """
        )
        self.conn.commit()

    def bulk_index(self, chunks: list[dict[str, Any]], *, clear: bool = True) -> int:
        """Insert chunks and populate the FTS5 inverted index inside a single transaction."""
        cur = self.conn.cursor()
        if clear:
            cur.execute("DELETE FROM chunks_fts")
            cur.execute("DELETE FROM chunks")
        rows = []
        for idx, ch in enumerate(chunks):
            rows.append(
                (
                    idx,
                    ch["chunk_id"],
                    ch["document_id"],
                    ch.get("tenant_id") or ch.get("scope") or PUBLIC_SCOPE,
                    ch.get("document_type"),
                    ch.get("court"),
                    ch.get("decision_date"),
                    int(ch["offset_start"]),
                    int(ch["offset_end"]),
                    int(ch.get("word_count", len(ch["text"].split()))),
                    ch["text"],
                )
            )
        cur.executemany(
            """
            INSERT INTO chunks (
                chunk_idx, chunk_id, document_id, tenant_id, document_type,
                court, decision_date, offset_start, offset_end, word_count, text
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        cur.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('rebuild')")
        self.conn.commit()
        return len(rows)

    def search(
        self,
        query: str,
        *,
        top_k: int = 20,
        active_tenant: str | None = None,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Run BM25 search via SQLite FTS5, enforcing tenant & metadata filters in SQL."""
        fts_query = build_fts5_query(query)
        if not fts_query:
            return []

        where_clauses = ["chunks_fts MATCH ?"]
        params: list[Any] = [fts_query]

        if active_tenant:
            where_clauses.append("(c.tenant_id = ? OR c.tenant_id = ?)")
            params.extend([PUBLIC_SCOPE, active_tenant])

        if filters:
            if filters.get("court") is not None:
                where_clauses.append("c.court = ?")
                params.append(filters["court"])
            if filters.get("document_type") is not None:
                where_clauses.append("c.document_type = ?")
                params.append(filters["document_type"])
            if filters.get("decision_date_to") is not None:
                where_clauses.append("(c.decision_date IS NOT NULL AND c.decision_date <= ?)")
                params.append(filters["decision_date_to"])

        params.append(top_k)
        sql = f"""
            SELECT
                c.chunk_idx, c.chunk_id, c.document_id, c.tenant_id,
                c.document_type, c.court, c.decision_date,
                c.offset_start, c.offset_end, c.word_count, c.text,
                bm25(chunks_fts) AS raw_bm25
            FROM chunks_fts
            JOIN chunks c ON c.chunk_idx = chunks_fts.rowid
            WHERE {' AND '.join(where_clauses)}
            ORDER BY raw_bm25 ASC
            LIMIT ?
        """
        cur = self.conn.execute(sql, params)
        results = []
        for row in cur.fetchall():
            # SQLite bm25() returns negative values where lower = better; negate for standard higher = better
            results.append(
                {
                    "chunk_idx": row["chunk_idx"],
                    "chunk_id": row["chunk_id"],
                    "document_id": row["document_id"],
                    "tenant_id": row["tenant_id"],
                    "document_type": row["document_type"],
                    "court": row["court"],
                    "decision_date": row["decision_date"],
                    "offset_start": row["offset_start"],
                    "offset_end": row["offset_end"],
                    "word_count": row["word_count"],
                    "text": row["text"],
                    "score": round(-float(row["raw_bm25"]), 6),
                    "method": "sqlite_fts5_bm25",
                }
            )
        return results

    def close(self) -> None:
        self.conn.close()
