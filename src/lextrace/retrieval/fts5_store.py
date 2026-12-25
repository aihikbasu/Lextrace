"""Scalable SQLite FTS5 inverted-index sparse retriever with metadata & tenant filtering.

v2 upgrades from minute-level IR audit:
1. Compound/hyphenated legal term expansion ('time-barred' -> '"time barred" OR "timebarred"').
2. Quoted adjacent phrase clauses for statutory citations & legal terms of art ('"section 74"').
3. Meta-research stopword filtering so long petition-derived queries stay sharp.
4. Incremental bulk_index(clear=False) primary-key safety (no UNIQUE collisions).
5. Thread-safe SQLite connection flag (check_same_thread=False) + context manager support.
6. Transparent null-date handling via include_unknown_dates & diagnostic counts.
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
    # Meta-research phrasing stopwords that dilute long petition-derived queries
    "uploaded", "find", "relevant", "material", "including", "supporting",
    "limiting", "describe", "discuss", "supplied", "extract",
}
_TOKEN_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)
_HYPHEN_TERM_RE = re.compile(r"\b([a-z]{2,})-([a-z]{2,}(?:-[a-z]{2,})*)\b", re.IGNORECASE)
_STATUTE_PHRASE_RE = re.compile(r"\b(section|sec|article|clause|rule|order)\.?\s+(\d+[a-z]?)\b", re.IGNORECASE)
_KEY_LEGAL_PHRASES = (
    "no dues",
    "ex facie",
    "time barred",
    "liquidated damages",
    "discharge voucher",
    "final bill",
    "full and final",
    "arbitration agreement",
    "pre estimate",
    "reasonable compensation",
)


def build_fts5_query(question: str) -> str:
    """Build an FTS5 query combining clean tokens, dehyphenated compounds, and legal phrases."""
    q_low = question.lower()
    clauses: list[str] = []
    seen: set[str] = set()

    def _add(clause: str) -> None:
        if clause not in seen:
            seen.add(clause)
            clauses.append(clause)

    # 1. Exact statutory phrase clauses (e.g., "section 74")
    for kind, num in _STATUTE_PHRASE_RE.findall(q_low):
        _add(f'"{kind} {num}"')

    # 2. Legal multi-word phrase clauses present in query
    q_space = re.sub(r"[-]+", " ", q_low)
    for phrase in _KEY_LEGAL_PHRASES:
        if phrase in q_space:
            _add(f'"{phrase}"')

    # 3. Hyphenated compound expansion (e.g., time-barred -> "time barred" & "timebarred")
    for m in _HYPHEN_TERM_RE.finditer(q_low):
        parts = m.group(0).split("-")
        spaced = " ".join(parts)
        joined = "".join(parts)
        _add(f'"{spaced}"')
        _add(f'"{joined}"')

    # 4. Standard content tokens (deduplicated, meta-stopwords removed)
    for t in _TOKEN_RE.findall(q_low):
        if t in _STOPWORDS or len(t) <= 1:
            continue
        _add(f'"{t}"')
        if len(clauses) >= 36:
            break

    return " OR ".join(clauses)


class SQLiteFTS5Store:
    """Disk-backed, thread-safe FTS5 BM25 store with metadata and multi-tenant isolation."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def __enter__(self) -> "SQLiteFTS5Store":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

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
        """Insert chunks safely (supports both full rebuild and incremental append)."""
        cur = self.conn.cursor()
        if clear:
            cur.execute("DELETE FROM chunks_fts")
            cur.execute("DELETE FROM chunks")
            start_idx = 0
        else:
            row = cur.execute("SELECT COALESCE(MAX(chunk_idx) + 1, 0) FROM chunks").fetchone()
            start_idx = int(row[0])

        rows = []
        for offset, ch in enumerate(chunks):
            rows.append(
                (
                    start_idx + offset,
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

    def count_null_dates(self, *, active_tenant: str | None = None) -> int:
        """Return number of chunks with unknown (NULL) decision_date for audit transparency."""
        if active_tenant:
            row = self.conn.execute(
                "SELECT COUNT(*) FROM chunks WHERE decision_date IS NULL AND (tenant_id = ? OR tenant_id = ?)",
                (PUBLIC_SCOPE, active_tenant),
            ).fetchone()
        else:
            row = self.conn.execute("SELECT COUNT(*) FROM chunks WHERE decision_date IS NULL").fetchone()
        return int(row[0])

    def search(
        self,
        query: str,
        *,
        top_k: int = 20,
        active_tenant: str | None = None,
        filters: dict[str, Any] | None = None,
        include_unknown_dates: bool = False,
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
                if include_unknown_dates:
                    where_clauses.append("(c.decision_date IS NULL OR c.decision_date <= ?)")
                else:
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
                    "method": "sqlite_fts5_bm25_v2",
                }
            )
        return results

    def close(self) -> None:
        self.conn.close()
