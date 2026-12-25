"""Novelty #2 v2: Query-aware adaptive weighted RRF + score-normalized fusion.

v2 upgrades from minute-level IR audit:
1. Uses lexical density ratio (normalized by query length) instead of raw hit count,
   preventing long petition-derived queries from being misclassified as citation_heavy.
2. Adds optional min-max score-blended fusion (score_blend_alpha > 0) so overwhelming
   exact BM25 matches aren't flattened to the same reward as weak dense cosine hits.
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
    r"\b(?:no-dues|no\s+dues|ex\s+facie|time-barred|timebarred|liquidated\s+damages|penalty|"
    r"pre-estimate|arbitration|forfeiture|impossibility|final\s+bill|discharge\s+voucher|"
    r"breach|compensation|stipulated)\b",
    re.IGNORECASE,
)
_IDENTIFIER_RE = re.compile(r"\b(?:INV|OCR|SYN)-\d{4}-\d{3,4}\b|\b[A-Z]-[A-Z]+-\d+\b")
_WORD_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)


@dataclass(frozen=True)
class QueryIntent:
    mode: str  # "citation_heavy" | "balanced" | "conceptual"
    statute_hits: int
    legal_term_hits: int
    identifier_hits: int
    lexical_density: float
    sparse_weight: float
    dense_weight: float
    rrf_k: int


def analyze_query_intent(query: str, *, base_rrf_k: int = 40) -> QueryIntent:
    """Classify query intent using explicit citation presence AND length-normalized density."""
    statute_hits = len(_STATUTE_REF_RE.findall(query))
    term_hits = len(_EXACT_LEGAL_TERM_RE.findall(query))
    id_hits = len(_IDENTIFIER_RE.findall(query))
    word_count = max(len(_WORD_RE.findall(query)), 1)

    weighted_hits = 2.0 * statute_hits + 2.0 * id_hits + 1.0 * term_hits
    density = weighted_hits / word_count

    # Explicit statute/ID in a focused query (or high lexical density) -> citation_heavy
    if (statute_hits >= 1 or id_hits >= 1) and word_count <= 22:
        return QueryIntent(
            mode="citation_heavy",
            statute_hits=statute_hits,
            legal_term_hits=term_hits,
            identifier_hits=id_hits,
            lexical_density=round(density, 4),
            sparse_weight=2.4,
            dense_weight=0.8,
            rrf_k=base_rrf_k,
        )
    if density >= 0.14:
        return QueryIntent(
            mode="citation_heavy",
            statute_hits=statute_hits,
            legal_term_hits=term_hits,
            identifier_hits=id_hits,
            lexical_density=round(density, 4),
            sparse_weight=2.2,
            dense_weight=0.9,
            rrf_k=base_rrf_k,
        )
    if weighted_hits >= 1.0:
        return QueryIntent(
            mode="balanced",
            statute_hits=statute_hits,
            legal_term_hits=term_hits,
            identifier_hits=id_hits,
            lexical_density=round(density, 4),
            sparse_weight=1.4,
            dense_weight=1.0,
            rrf_k=base_rrf_k,
        )
    return QueryIntent(
        mode="conceptual",
        statute_hits=0,
        legal_term_hits=0,
        identifier_hits=0,
        lexical_density=0.0,
        sparse_weight=1.0,
        dense_weight=1.3,
        rrf_k=base_rrf_k,
    )


def _minmax_normalize(hits: list[dict[str, Any]]) -> dict[str, float]:
    """Return min-max normalized scores in [0, 1] keyed by chunk_id."""
    if not hits:
        return {}
    vals = [float(h.get("score", 0.0)) for h in hits]
    lo, hi = min(vals), max(vals)
    span = hi - lo
    if span <= 1e-12:
        return {h["chunk_id"]: 1.0 for h in hits}
    return {h["chunk_id"]: (float(h.get("score", 0.0)) - lo) / span for h in hits}


def adaptive_rrf_fuse(
    query: str,
    sparse_hits: list[dict[str, Any]],
    dense_hits: list[dict[str, Any]],
    *,
    top_k: int = 20,
    base_rrf_k: int = 40,
    fixed_weights: tuple[float, float] | None = None,
    score_blend_alpha: float = 0.0,
) -> tuple[list[dict[str, Any]], QueryIntent]:
    """Fuse sparse and dense hits using query-aware weighted RRF (+ optional score blending).

    When score_blend_alpha > 0 (e.g., 0.35), blends min-max normalized raw scores with
    weighted RRF so strong exact BM25 matches aren't flattened by rank-only fusion.
    """
    intent = analyze_query_intent(query, base_rrf_k=base_rrf_k)
    w_s, w_d = fixed_weights if fixed_weights is not None else (intent.sparse_weight, intent.dense_weight)
    k = intent.rrf_k
    alpha = max(0.0, min(1.0, float(score_blend_alpha)))

    s_norm = _minmax_normalize(sparse_hits) if alpha > 0 else {}
    d_norm = _minmax_normalize(dense_hits) if alpha > 0 else {}

    rrf_scores: dict[str, float] = {}
    items_by_id: dict[str, dict[str, Any]] = {}
    s_rank_map: dict[str, int] = {}
    d_rank_map: dict[str, int] = {}

    for rank, h in enumerate(sparse_hits, start=1):
        cid = h["chunk_id"]
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + w_s / (k + rank)
        items_by_id.setdefault(cid, h)
        s_rank_map[cid] = rank

    for rank, h in enumerate(dense_hits, start=1):
        cid = h["chunk_id"]
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + w_d / (k + rank)
        items_by_id.setdefault(cid, h)
        d_rank_map[cid] = rank

    final_scores: dict[str, float] = {}
    if alpha > 0:
        max_rrf = max(rrf_scores.values()) if rrf_scores else 1.0
        w_sum = max(w_s + w_d, 1e-9)
        for cid, r_sc in rrf_scores.items():
            raw_blend = (w_s * s_norm.get(cid, 0.0) + w_d * d_norm.get(cid, 0.0)) / w_sum
            rrf_norm = r_sc / max(max_rrf, 1e-12)
            final_scores[cid] = (1.0 - alpha) * rrf_norm + alpha * raw_blend
    else:
        final_scores = rrf_scores

    ordered = sorted(final_scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
    results: list[dict[str, Any]] = []
    for cid, sc in ordered:
        rec = dict(items_by_id[cid])
        rec["score"] = round(float(sc), 6)
        rec["method"] = (
            f"adaptive_hybrid_v2_{intent.mode}"
            if fixed_weights is None
            else "fixed_hybrid_rrf"
        )
        rec["sparse_rank"] = s_rank_map.get(cid)
        rec["dense_rank"] = d_rank_map.get(cid)
        rec["w_sparse"] = w_s
        rec["w_dense"] = w_d
        rec["score_blend_alpha"] = alpha
        results.append(rec)
    return results, intent
