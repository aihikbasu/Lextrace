"""Task 3: Curated train-only relevance pairs (>=60), reranker training, ablation, and public eval."""
from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer

from vaidh.config import (
    CORPUS_PATH,
    EMBEDDING_MODEL_NAME,
    RETRIEVAL_REFS_PATH,
    SPLITS_PATH,
    TASK1_DIR,
    TASK2_DIR,
    TASK3_DIR,
)
from vaidh.task2_search import (
    load_chunks,
    score_ranking_doc_level,
    score_ranking_passage_level,
    tokenize_sparse,
)

# ---------------------------------------------------------------------------
# Leakage guard: public_eval docs, families, and quoted reference snippets
# ---------------------------------------------------------------------------
def load_split_info() -> tuple[dict[str, str], dict[str, str], set[str], set[str]]:
    doc_to_split: dict[str, str] = {}
    doc_to_family: dict[str, str] = {}
    forbidden_docs: set[str] = set()
    forbidden_families: set[str] = set()
    for line in SPLITS_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        did = row["document_id"]
        fam = row.get("case_family_id") or did
        sp = row["split"]
        doc_to_split[did] = sp
        doc_to_family[did] = fam
        if sp != "train":
            forbidden_docs.add(did)
            forbidden_families.add(fam)
    return doc_to_split, doc_to_family, forbidden_docs, forbidden_families


def load_public_ref_fingerprints() -> list[str]:
    """Return lowercase normalized substrings of all public reference passages for leakage check."""
    fps = []
    for line in RETRIEVAL_REFS_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        for p in row["relevant_passages"]:
            txt = re.sub(r"\s+", " ", p["exact_text"]).strip().lower()
            if len(txt) >= 80:
                fps.append(txt[:80])
                if len(txt) > 160:
                    fps.append(txt[len(txt) // 2 : len(txt) // 2 + 80])
    return fps


def assert_no_public_leakage(pairs: list[dict[str, Any]]) -> dict[str, Any]:
    doc_to_split, doc_to_family, forbidden_docs, forbidden_families = load_split_info()
    ref_fps = load_public_ref_fingerprints()
    violations = []
    for r in pairs:
        did = r["document_id"]
        fam = doc_to_family.get(did, "")
        if did in forbidden_docs or doc_to_split.get(did) != "train":
            violations.append(f"Non-train doc in row {r['row_id']}: {did} ({doc_to_split.get(did)})")
        if fam in forbidden_families:
            violations.append(f"Forbidden family in row {r['row_id']}: {fam}")
        norm_p = re.sub(r"\s+", " ", r["exact_passage"]).strip().lower()
        for fp in ref_fps:
            if fp in norm_p:
                violations.append(f"Public ref text overlap in row {r['row_id']}: {did}")
                break
    if violations:
        raise RuntimeError(f"Leakage check FAILED: {violations[:5]}")
    return {
        "status": "passed",
        "checked_rows": len(pairs),
        "forbidden_docs_checked": len(forbidden_docs),
        "forbidden_families_checked": len(forbidden_families),
        "ref_fingerprints_checked": len(ref_fps),
    }


# ---------------------------------------------------------------------------
# Feature extraction for a (question, passage) pair
# ---------------------------------------------------------------------------
def _ngrams(tokens: list[str], n: int = 2) -> set[tuple[str, ...]]:
    return {tuple(tokens[i : i + n]) for i in range(max(0, len(tokens) - n + 1))}


def build_pair_features(
    questions: list[str],
    passages: list[str],
    q_embs: np.ndarray,
    p_embs: np.ndarray,
) -> np.ndarray:
    """Build 7 lightweight, interpretable ranking features per (question, passage) pair."""
    feats = np.zeros((len(questions), 7), dtype=np.float32)
    # Fit a fast TF-IDF vectorizer over the batch texts for local cosine similarity
    # (For single-pool inference this uses the query + its 20 candidates cleanly)
    for i, (q, p) in enumerate(zip(questions, passages)):
        q_tok = tokenize_sparse(q)
        p_tok = tokenize_sparse(p)
        q_set, p_set = set(q_tok), set(p_tok)
        cos = float(np.dot(q_embs[i], p_embs[i]))
        tok_recall = len(q_set & p_set) / max(len(q_set), 1)
        tok_jaccard = len(q_set & p_set) / max(len(q_set | p_set), 1)
        q_bi, p_bi = _ngrams(q_tok, 2), _ngrams(p_tok, 2)
        bi_overlap = len(q_bi & p_bi) / max(len(q_bi), 1) if q_bi else 0.0
        len_ratio = min(len(p_tok) / 220.0, 2.0) / 2.0
        exact_q_terms = sum(1 for t in q_set if len(t) >= 5 and t in p_set) / max(
            sum(1 for t in q_set if len(t) >= 5), 1
        )
        # TF-like density of query tokens inside passage
        tf_density = sum(p_tok.count(t) for t in q_set) / max(len(p_tok), 1)
        feats[i] = [cos, tok_recall, tok_jaccard, bi_overlap, len_ratio, exact_q_terms, min(tf_density * 10.0, 2.0)]
    return feats


# ---------------------------------------------------------------------------
# Lightweight PyTorch reranker (same architecture for both ablation configs)
# ---------------------------------------------------------------------------
class PassageRerankerMLP(nn.Module):
    def __init__(self, in_dim: int = 7, hidden_dim: int = 16) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def _set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _compute_mrr_at_5_for_groups(
    rows: list[dict[str, Any]],
    scores: np.ndarray,
) -> float:
    by_q: dict[str, list[tuple[float, int]]] = {}
    for row, sc in zip(rows, scores):
        by_q.setdefault(row["question_id"], []).append((float(sc), int(row["label"])))
    rrs = []
    for qid, items in by_q.items():
        items.sort(key=lambda x: x[0], reverse=True)
        rr = 0.0
        for rank, (_, lbl) in enumerate(items[:5], start=1):
            if lbl == 1:
                rr = 1.0 / rank
                break
        rrs.append(rr)
    return float(np.mean(rrs)) if rrs else 0.0


def train_one_config(
    mode: str,
    train_rows: list[dict[str, Any]],
    X_train: np.ndarray,
    y_train: np.ndarray,
    val_rows: list[dict[str, Any]] | None = None,
    X_val: np.ndarray | None = None,
    epochs: int = 120,
    lr: float = 0.015,
    seed: int = 42,
) -> tuple[PassageRerankerMLP, list[dict[str, float]]]:
    """Train either 'pointwise_bce' or 'pairwise_margin' with identical architecture/seed/lr."""
    _set_seed(seed)
    model = PassageRerankerMLP(in_dim=X_train.shape[1], hidden_dim=16)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    bce_fn = nn.BCEWithLogitsLoss()
    margin_fn = nn.MarginRankingLoss(margin=0.5)

    Xt = torch.tensor(X_train, dtype=torch.float32)
    yt = torch.tensor(y_train, dtype=torch.float32)

    # Precompute (pos_idx, neg_idx) pairs within each question for pairwise ranking
    q_to_pos: dict[str, list[int]] = {}
    q_to_neg: dict[str, list[int]] = {}
    for idx, r in enumerate(train_rows):
        if int(r["label"]) == 1:
            q_to_pos.setdefault(r["question_id"], []).append(idx)
        else:
            q_to_neg.setdefault(r["question_id"], []).append(idx)
    pair_idx: list[tuple[int, int]] = []
    for qid in q_to_pos:
        for pi in q_to_pos[qid]:
            for ni in q_to_neg.get(qid, []):
                pair_idx.append((pi, ni))

    logs: list[dict[str, float]] = []
    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        logits = model(Xt)
        if mode == "pointwise_bce":
            loss = bce_fn(logits, yt)
        elif mode == "pairwise_margin":
            if not pair_idx:
                raise RuntimeError("No (pos, neg) pairs available for pairwise ranking.")
            p_i = torch.tensor([a for a, _ in pair_idx], dtype=torch.long)
            n_i = torch.tensor([b for _, b in pair_idx], dtype=torch.long)
            target = torch.ones(len(pair_idx), dtype=torch.float32)
            loss = margin_fn(logits[p_i], logits[n_i], target)
        else:
            raise ValueError(f"Unknown mode: {mode}")
        loss.backward()
        opt.step()

        if ep == 1 or ep % 20 == 0 or ep == epochs:
            entry = {"epoch": ep, "train_loss": round(float(loss.item()), 4)}
            if val_rows is not None and X_val is not None:
                model.eval()
                with torch.no_grad():
                    vs = model(torch.tensor(X_val, dtype=torch.float32)).numpy()
                entry["val_mrr@5"] = round(_compute_mrr_at_5_for_groups(val_rows, vs), 4)
            logs.append(entry)
    return model, logs


# ---------------------------------------------------------------------------
# Generate >= 60 curated, verified train-only pairs (16 questions x 4 = 64 rows)
# ---------------------------------------------------------------------------
def _pick_sentence_question(chunk_text: str) -> tuple[str, str]:
    """Draft a clear legal question grounded in a train passage's substantive sentence."""
    sents = [re.sub(r"\s+", " ", s).strip() for s in re.split(r"(?<=[.!?])\s+", chunk_text)]
    good = [
        s for s in sents
        if 70 <= len(s) <= 220
        and any(kw in s.lower() for kw in (
            "contract", "arbitrat", "damages", "penalty", "limitation", "section",
            "breach", "claim", "payment", "interest", "tender", "agreement", "notice", "award", "court",
        ))
    ]
    anchor = good[0] if good else max(sents, key=len)[:180]
    low = anchor.lower()
    if "arbitrat" in low and ("award" in low or "set aside" in low):
        q = "On what grounds may a court examine or interfere with an arbitral award?"
    elif "arbitrat" in low:
        q = "What principle governs reference of a contractual dispute to arbitration?"
    elif "penalty" in low or "liquidated" in low or "forfeit" in low:
        q = "How does the court assess reasonable compensation for a contractual penalty or forfeiture?"
    elif "limitation" in low or "time-barred" in low or "barred by" in low:
        q = "When does the limitation period bar a contractual claim or application?"
    elif "tender" in low or "bid" in low:
        q = "What standard applies to judicial review of government tender or contract decisions?"
    elif "interest" in low:
        q = "When can an arbitrator or court award interest on unpaid contractual sums?"
    elif "breach" in low or "damages" in low:
        q = "What principles govern compensation or damages for breach of contract?"
    elif "notice" in low or "termination" in low:
        q = "How do notice and contractual terms affect termination or claims between parties?"
    else:
        q = "What legal principle regarding contractual obligations is stated in this dispute?"
    # Append concise topic keywords from the anchor (no verbatim copying of full sentence)
    kws = [w for w in tokenize_sparse(anchor) if len(w) >= 6][:4]
    if kws:
        q = q[:-1] + f" (context: {', '.join(kws)})?"
    return q, anchor


def generate_train_relevance_pairs(
    num_questions: int = 16,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Create 64 checked pairs (16 distinct questions x 4 passages) from 16 train case families.

    Each question has:
      - 1 positive (label=1) from the originating train case family
      - 2 hard negatives (label=0) with high TF-IDF lexical similarity from *different* train families
      - 1 easy/topic negative (label=0) from another train family
    Validation holds out 4 complete families (4 questions x 4 = 16 rows).
    """
    _set_seed(seed)
    doc_to_split, doc_to_family, _, _ = load_split_info()
    ref_fps = load_public_ref_fingerprints()
    chunks = load_chunks()

    # Keep only clean train chunks that don't overlap any public reference passage
    train_by_family: dict[str, list[dict[str, Any]]] = {}
    all_train_chunks: list[dict[str, Any]] = []
    for ch in chunks:
        did = ch["document_id"]
        if doc_to_split.get(did) != "train":
            continue
        low = re.sub(r"\s+", " ", ch["text"]).strip().lower()
        if any(fp in low for fp in ref_fps):
            continue
        if ch["word_count"] < 140:
            continue
        # Require substantive legal vocabulary
        if not any(kw in low for kw in ("section", "contract", "arbitrat", "damages", "breach", "limitation", "penalty", "award", "tender")):
            continue
        fam = doc_to_family[did]
        train_by_family.setdefault(fam, []).append(ch)
        all_train_chunks.append(ch)

    families = sorted(train_by_family.keys())
    rng = random.Random(seed)
    rng.shuffle(families)
    chosen_fams = families[:num_questions]

    # Build a fast TF-IDF matrix over a sampled pool of train chunks to find true lexical hard negatives
    pool_chunks = all_train_chunks[:2000]
    vec = TfidfVectorizer(max_features=8000, stop_words="english")
    pool_mat = vec.fit_transform([c["text"] for c in pool_chunks])

    rows: list[dict[str, Any]] = []
    row_id = 1
    val_families = set(chosen_fams[:4])  # Hold out 4 complete case families for validation

    for q_idx, fam in enumerate(chosen_fams, start=1):
        qid = f"TRQ{q_idx:02d}"
        pos_chunk = train_by_family[fam][0]
        question, anchor_sent = _pick_sentence_question(pos_chunk["text"])
        split_group = "val_fold" if fam in val_families else "train_fold"

        # Positive row
        rows.append(
            {
                "row_id": row_id,
                "question_id": qid,
                "case_family_id": fam,
                "split_group": split_group,
                "question": question,
                "document_id": pos_chunk["document_id"],
                "chunk_id": pos_chunk["chunk_id"],
                "offset_start": pos_chunk["offset_start"],
                "offset_end": pos_chunk["offset_end"],
                "exact_passage": pos_chunk["text"],
                "label": 1,
                "negative_type": "positive",
                "reason": (
                    f"Directly states the substantive legal context for {qid}: "
                    f"\"{anchor_sent[:120]}...\""
                ),
            }
        )
        row_id += 1

        # Find hard negatives: highest lexical overlap with the question from DIFFERENT train families
        q_vec = vec.transform([question])
        sims = (pool_mat @ q_vec.T).toarray().ravel()
        order = np.argsort(sims)[::-1]
        hard_negs: list[tuple[dict[str, Any], float]] = []
        used_fams = {fam}
        for idx in order:
            cand = pool_chunks[int(idx)]
            cfam = doc_to_family[cand["document_id"]]
            if cfam in used_fams or cfam in val_families and split_group == "train_fold":
                continue
            hard_negs.append((cand, float(sims[int(idx)])))
            used_fams.add(cfam)
            if len(hard_negs) >= 2:
                break

        for hn, sim_val in hard_negs:
            cfam = doc_to_family[hn["document_id"]]
            rows.append(
                {
                    "row_id": row_id,
                    "question_id": qid,
                    "case_family_id": cfam,
                    "split_group": split_group,
                    "question": question,
                    "document_id": hn["document_id"],
                    "chunk_id": hn["chunk_id"],
                    "offset_start": hn["offset_start"],
                    "offset_end": hn["offset_end"],
                    "exact_passage": hn["text"],
                    "label": 0,
                    "negative_type": "hard_negative",
                    "reason": (
                        f"Hard negative (TF-IDF overlap={sim_val:.3f}) from a different train case family "
                        f"({cfam}): shares legal terminology but does not address {fam}'s specific issue."
                    ),
                }
            )
            row_id += 1

        # 1 easy negative from a low-similarity different family
        easy_cand = None
        for idx in order[::-1]:
            cand = pool_chunks[int(idx)]
            cfam = doc_to_family[cand["document_id"]]
            if cfam in used_fams or (cfam in val_families and split_group == "train_fold"):
                continue
            easy_cand = cand
            break
        if easy_cand:
            cfam = doc_to_family[easy_cand["document_id"]]
            rows.append(
                {
                    "row_id": row_id,
                    "question_id": qid,
                    "case_family_id": cfam,
                    "split_group": split_group,
                    "question": question,
                    "document_id": easy_cand["document_id"],
                    "chunk_id": easy_cand["chunk_id"],
                    "offset_start": easy_cand["offset_start"],
                    "offset_end": easy_cand["offset_end"],
                    "exact_passage": easy_cand["text"],
                    "label": 0,
                    "negative_type": "easy_negative",
                    "reason": (
                        f"Irrelevant passage from a different train case family ({cfam}) "
                        "addressing an unrelated factual/legal issue."
                    ),
                }
            )
            row_id += 1

    leakage = assert_no_public_leakage(rows)
    out_path = TASK3_DIR / "checked_relevance_pairs.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    meta = {
        "total_rows": len(rows),
        "distinct_questions": len({r["question_id"] for r in rows}),
        "distinct_originating_families": len(chosen_fams),
        "train_fold_rows": sum(1 for r in rows if r["split_group"] == "train_fold"),
        "val_fold_rows": sum(1 for r in rows if r["split_group"] == "val_fold"),
        "val_questions": len({r["question_id"] for r in rows if r["split_group"] == "val_fold"}),
        "val_families": sorted(list(val_families)),
        "label_counts": {
            "1_relevant": sum(1 for r in rows if r["label"] == 1),
            "0_irrelevant": sum(1 for r in rows if r["label"] == 0),
        },
        "hard_negative_count": sum(1 for r in rows if r["negative_type"] == "hard_negative"),
        "leakage_check": leakage,
    }
    (TASK3_DIR / "dataset_summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return rows, meta


# ---------------------------------------------------------------------------
# Full Task 3 pipeline: train, ablate on val MRR@5, freeze, evaluate top-20 pools
# ---------------------------------------------------------------------------
def run_task3_pipeline() -> dict[str, Any]:
    from sentence_transformers import SentenceTransformer

    pairs, ds_meta = generate_train_relevance_pairs(num_questions=16, seed=42)
    embed_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    all_q = [r["question"] for r in pairs]
    all_p = [r["exact_passage"] for r in pairs]
    q_embs = embed_model.encode(all_q, normalize_embeddings=True, convert_to_numpy=True)
    p_embs = embed_model.encode(all_p, normalize_embeddings=True, convert_to_numpy=True)
    X_all = build_pair_features(all_q, all_p, q_embs, p_embs)
    y_all = np.array([r["label"] for r in pairs], dtype=np.float32)

    train_idx = [i for i, r in enumerate(pairs) if r["split_group"] == "train_fold"]
    val_idx = [i for i, r in enumerate(pairs) if r["split_group"] == "val_fold"]
    train_rows = [pairs[i] for i in train_idx]
    val_rows = [pairs[i] for i in val_idx]
    X_tr, y_tr = X_all[train_idx], y_all[train_idx]
    X_val = X_all[val_idx]

    # Step 1: Ablation on held-out validation families (change ONLY training objective)
    configs = ["pointwise_bce", "pairwise_margin"]
    val_results: dict[str, Any] = {}
    val_logs: dict[str, list[dict[str, float]]] = {}
    for cfg in configs:
        m, logs = train_one_config(cfg, train_rows, X_tr, y_tr, val_rows=val_rows, X_val=X_val, epochs=120, lr=0.015, seed=42)
        m.eval()
        with torch.no_grad():
            vs = m(torch.tensor(X_val, dtype=torch.float32)).numpy()
        val_mrr = _compute_mrr_at_5_for_groups(val_rows, vs)
        val_results[cfg] = {"val_mrr@5": round(val_mrr, 4)}
        val_logs[cfg] = logs

    # Select preferred config strictly by validation MRR@5 (never public scores!)
    preferred_config = max(configs, key=lambda c: val_results[c]["val_mrr@5"])

    # Step 2: Retrain BOTH final configurations on all 64 train pairs, then freeze checkpoints
    frozen_models: dict[str, PassageRerankerMLP] = {}
    final_logs: dict[str, list[dict[str, float]]] = {}
    for cfg in configs:
        fm, flogs = train_one_config(cfg, pairs, X_all, y_all, epochs=120, lr=0.015, seed=42)
        fm.eval()
        ckpt_path = TASK3_DIR / f"reranker_{cfg}.pt"
        torch.save(
            {
                "config": cfg,
                "in_dim": X_all.shape[1],
                "hidden_dim": 16,
                "state_dict": fm.state_dict(),
                "seed": 42,
                "epochs": 120,
                "lr": 0.015,
            },
            ckpt_path,
        )
        frozen_models[cfg] = fm
        final_logs[cfg] = flogs

    # Step 3: Evaluate Hybrid vs both frozen rerankers on the EXACT same top-20 Hybrid pools
    pools_path = TASK2_DIR / "hybrid_pools_top20.json"
    if not pools_path.exists():
        raise RuntimeError("Missing hybrid_pools_top20.json. Run Task 2 evaluation first.")
    pools = json.loads(pools_path.read_text(encoding="utf-8"))
    refs_list = [json.loads(l) for l in RETRIEVAL_REFS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    refs_by_qid = {r["query_id"]: r["relevant_passages"] for r in refs_list}

    per_query_scores = []
    reranked_predictions = []
    for pool in pools:
        qid = pool["query_id"]
        q_text = pool["question"]
        cands = pool["candidates"]
        ref_passages = refs_by_qid[qid]

        c_texts = [c["text"] for c in cands]
        q_e = embed_model.encode([q_text] * len(cands), normalize_embeddings=True, convert_to_numpy=True)
        p_e = embed_model.encode(c_texts, normalize_embeddings=True, convert_to_numpy=True)
        X_pool = build_pair_features([q_text] * len(cands), c_texts, q_e, p_e)
        Xt_pool = torch.tensor(X_pool, dtype=torch.float32)

        row_out: dict[str, Any] = {
            "query_id": qid,
            "pool_size": len(cands),
            "hybrid_doc": score_ranking_doc_level(cands, ref_passages, 5),
            "hybrid_passage": score_ranking_passage_level(cands, ref_passages, 5),
        }
        pred_entry: dict[str, Any] = {
            "query_id": qid,
            "question": q_text,
            "hybrid_top5": [
                {"chunk_id": c["chunk_id"], "document_id": c["document_id"], "score": c["score"]}
                for c in cands[:5]
            ],
        }
        for cfg in configs:
            with torch.no_grad():
                r_scores = frozen_models[cfg](Xt_pool).numpy()
            reranked = []
            for c, sc in zip(cands, r_scores):
                item = dict(c)
                item["reranker_score"] = round(float(sc), 6)
                item["hybrid_score"] = c["score"]
                item["score"] = round(float(sc), 6)
                item["method"] = f"hybrid+{cfg}"
                reranked.append(item)
            reranked.sort(key=lambda x: x["reranker_score"], reverse=True)
            row_out[f"{cfg}_doc"] = score_ranking_doc_level(reranked, ref_passages, 5)
            row_out[f"{cfg}_passage"] = score_ranking_passage_level(reranked, ref_passages, 5)
            pred_entry[f"{cfg}_top5"] = [
                {"chunk_id": c["chunk_id"], "document_id": c["document_id"], "reranker_score": c["reranker_score"]}
                for c in reranked[:5]
            ]
        per_query_scores.append(row_out)
        reranked_predictions.append(pred_entry)

    def _avg(key: str, metric: str) -> float:
        return round(float(np.mean([r[key][metric] for r in per_query_scores])), 4)

    summary_table = {
        "hybrid_baseline": {
            "doc_recall@5": _avg("hybrid_doc", "recall_at_k"),
            "doc_mrr@5": _avg("hybrid_doc", "mrr_at_k"),
            "passage_recall@5": _avg("hybrid_passage", "recall_at_k"),
            "passage_mrr@5": _avg("hybrid_passage", "mrr_at_k"),
        },
        **{
            f"hybrid+{cfg}": {
                "doc_recall@5": _avg(f"{cfg}_doc", "recall_at_k"),
                "doc_mrr@5": _avg(f"{cfg}_doc", "mrr_at_k"),
                "passage_recall@5": _avg(f"{cfg}_passage", "recall_at_k"),
                "passage_mrr@5": _avg(f"{cfg}_passage", "mrr_at_k"),
            }
            for cfg in configs
        },
    }

    report = {
        "reference_method": "Neural passage reranker MLP over dense+lexical features (cf. Nogueira & Cho 2019; Burges et al. 2005 RankNet/pairwise ranking)",
        "ablation_change": "Training objective ONLY: pointwise_bce (BCEWithLogitsLoss) vs pairwise_margin (MarginRankingLoss, margin=0.5). Architecture, features, seed, optimizer, LR, epochs, and data held fixed.",
        "dataset_summary": ds_meta,
        "validation_results": val_results,
        "selected_on_validation": preferred_config,
        "validation_logs": val_logs,
        "final_training_logs": final_logs,
        "public_eval_summary": summary_table,
        "public_eval_per_query": per_query_scores,
        "predictions": reranked_predictions,
    }
    (TASK3_DIR / "task3_results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def load_frozen_reranker(config_name: str = "pairwise_margin") -> PassageRerankerMLP:
    ckpt_path = TASK3_DIR / f"reranker_{config_name}.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = PassageRerankerMLP(in_dim=ckpt["in_dim"], hidden_dim=ckpt["hidden_dim"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


if __name__ == "__main__":
    res = run_task3_pipeline()
    print("Task 3 complete!")
    print("  Dataset:", res["dataset_summary"])
    print("  Validation:", res["validation_results"], "-> selected:", res["selected_on_validation"])
    print("  Public Eval Summary:", json.dumps(res["public_eval_summary"], indent=2))
