"""Novelty #2: Query-aware adaptive weighted RRF fusion for legal retrieval.

Motivation from baseline measurements:
- On legal queries with explicit statutory citations ('Section 74', 'Section 56'),
  legal terms of art ('no-dues certificate', 'ex facie time-barred'), or IDs,
  lexical BM25 outperformed general-domain dense embeddings (Doc MRR@5: 0.9250 vs 0.8167).
- Fixed equal-weight RRF (1.0 / 1.0) diluted sparse precision down to 0.8583.

This module inspects query intent and dynamically allocates sparse vs. dense
weights in Reciprocal Rank Fusion (RRF), recording full weight/rank provenance
for every returned passage.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

_STATUTE_REF_RE = re.compile(
    r"\b(?:section|sec\.?|article|clause|rule|order)\s+\d+[a-z]?(?:\(\d+\))?|\bact\b",
    re.IGNORECASE,
)
_EXACT_LEGAL_TERM_RE = re.compile(
    r"\b(?:no-dues|no\s+dues|ex\s+facie|time-barred|liquidated\s+damages|penalty|"
    r"pre-estimate|arbitration|forfeiture|impossibility|final\s+bill|discharge\s+voucher|"
    r"breach|compensation|stipulated)\b",
    re.IGNORECASE,
)
_IDENTIFIER_RE = re.compile(r"\b(?:INV|OCR|SYN)-\d{4}-\d{3,4}\b|\b[A-Z]-[A-Z]+-\d+\b")


@dataclass(frozen=True)
class QueryIntent:
    mode: str  # "citation_heavy" | "balanced" | "conceptual"
    statute_hits: int
    legal_term_hits: int
    identifier_hits: int
    sparse_weight: float
    dense_weight: float
    rrf_k: int


def analyze_query_intent(query: str, *, base_rrf_k: int = 40) -> QueryIntent:
    """Classify a legal query and compute adaptive (sparse_weight, dense_weight) for RRF."""
    statute_hits = len(_STATUTE_REF_RE.findall(query))
    term_hits = len(_EXACT_LEGAL_TERM_RE.findall(query))
    id_hits = len(_IDENTIFIER_RE.findall(query))
    lexical_signal = 2 * statute_hits + 2 * id_hits + term_hits

    if lexical_signal >= 2:
        # Strong statutory / exact-term / ID signal: favor BM25/FTS5 strongly while keeping dense recall
        return QueryIntent(
            mode="citation_heavy",
            statute_hits=statute_hits,
            legal_term_hits=term_hits,
            identifier_hits=id_hits,
            sparse_weight=2.4,
            dense_weight=0.8,
            rrf_k=base_rrf_k,
        )
    if lexical_signal == 1:
        return QueryIntent(
            mode="balanced",
            statute_hits=statute_hits,
            legal_term_hits=term_hits,
            identifier_hits=id_hits,
            sparse_weight=1.5,
            dense_weight=1.0,
            rrf_k=base_rrf_k,
        )
    return QueryIntent(
        mode="conceptual",
        statute_hits=0,
        legal_term_hits=0,
        identifier_hits=0,
        sparse_weight=1.0,
        dense_weight=1.3,
        rrf_k=base_rrf_k,
    )


def adaptive_rrf_fuse(
    query: str,
    sparse_hits: list[dict[str, Any]],
    dense_hits: list[dict[str, Any]],
    *,
    top_k: int = 20,
    base_rrf_k: int = 40,
    fixed_weights: tuple[float, float] | None = None,
) -> tuple[list[dict[str, Any]], QueryIntent]:
    """Fuse sparse and dense ranked lists using query-aware adaptive weighted RRF."""
    intent = analyze_query_intent(query, base_rrf_k=base_rrf_k)
    w_s, w_d = fixed_weights if fixed_weights is not None else (intent.sparse_weight, intent.dense_weight)
    k = intent.rrf_k

    fused_scores: dict[str, float] = {}
    items_by_id: dict[str, dict[str, Any]] = {}
    s_rank_map: dict[str, int] = {}
    d_rank_map: dict[str, int] = {}

    for rank, h in enumerate(sparse_hits, start=1):
        cid = h["chunk_id"]
        fused_scores[cid] = fused_scores.get(cid, 0.0) + w_s / (k + rank)
        items_by_id.setdefault(cid, h)
        s_rank_map[cid] = rank

    for rank, h in enumerate(dense_hits, start=1):
        cid = h["chunk_id"]
        fused_scores[cid] = fused_scores.get(cid, 0.0) + w_d / (k + rank)
        items_by_id.setdefault(cid, h)
        d_rank_map[cid] = rank

    ordered = sorted(fused_scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
    results: list[dict[str, Any]] = []
    for cid, sc in ordered:
        rec = dict(items_by_id[cid])
        rec["score"] = round(float(sc), 6)
        rec["method"] = f"adaptive_hybrid_{intent.mode}" if fixed_weights is None else "fixed_hybrid_rrf"
        rec["sparse_rank"] = s_rank_map.get(cid)
        rec["dense_rank"] = d_rank_map.get(cid)
        rec["w_sparse"] = w_s
        rec["w_dense"] = w_d
        results.append(rec)
    return results, intent
