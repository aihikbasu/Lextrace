# Vaidh — Technical Report
**Applied AI Developer Internship Assignment • Exploration Lab, IIT Kanpur**

## 1. System Overview
**Vaidh** is a local, CPU-friendly legal AI assistant built with Streamlit, PyMuPDF, EasyOCR, BM25Okapi, `all-MiniLM-L6-v2`, NetworkX, and DistilBERT (`distilbert-base-uncased`). It keeps all 244 shared public corpus records (1,000,000 words, 5,617 overlapping chunks) searchable while strictly isolating Client A (`matter-a`) and Client B (`matter-b`) private PDFs, meeting transcripts, generated minutes, and scoped caches (`vaidh/isolation.py`).

## 2. Task 1 — Ingestion, OCR, Deduplication & Chunking
- Processed the 4 required public PDF pages and 5 one-page client PDFs with native PyMuPDF extraction and EasyOCR fallback (`vaidh/task1_ingest.py`).
- **OCR CER (synthetic scans):** English `controlled-ocr-en` achieved **exact CER = 0.0063** (ws-norm `0.0063`; numbers and all 3 `not` negations preserved). Hindi `controlled-ocr-hi` achieved **exact CER = 0.1042** (ws-norm `0.0977`; all 4 `नहीं` negations and numeric values preserved; errors stemmed from ASCII vs. Devanagari digits such as `4,80,000 → ४,८०,०००` and danda `। → |`).
- **Real PDF trap observed:** Native PyMuPDF extraction on `statute_contract_source_hi.pdf` p. 2 produced Devanagari glyph-order corruption (`नहीं` → `िहीं`), underscoring the need to inspect extracted text against the visible page.
- **Duplicate & version tracking:** SHA-256 matched `statute_contract_source_hi.pdf` and `statute_contract_source_hi_duplicate.pdf` (`99f550c8…`, `duplicate_alias_detected`), retaining an alias without duplicating ingestion. Client A's `response_v1.pdf` stays accessible via immutable links with a superseded notice after `response_v2.pdf` is selected.
- **Corpus chunking:** All **244 records / 1,000,000 words** split into **5,617 chunks** (`target=220`, `overlap=40` words) preserving zero-based Unicode code-point offsets.

## 3. Task 2 — Full-Corpus Search & Mini GraphRAG
All three retrievers index the full 244 records / 1,000,000 words / 5,617 chunks (`vaidh/task2_search.py`). Metadata filters treat `null` as "no filter" so `Q09` never excludes `statute-contract-extract`. Q10's query is auto-derived from `petition.pdf`. Matching rules (fixed before evaluation): **doc-level** exact `document_id` deduplicated before top-5; **passage-level** same `document_id` and overlap ≥ 20% of ref span or ≥ 80 chars, each ref counted once.

| Method | Doc Recall@5 | Doc MRR@5 | Passage Recall@5 | Passage MRR@5 |
| --- | ---: | ---: | ---: | ---: |
| Sparse (BM25Okapi) | **1.0000** | **0.9250** | **0.8000** | **0.6667** |
| Dense (`all-MiniLM-L6-v2`) | 1.0000 | 0.8167 | 0.7500 | 0.6033 |
| Hybrid (RRF, k=60) | 1.0000 | 0.8583 | 0.6500 | 0.5700 |

**Finding:** BM25 outperformed general-domain MiniLM embeddings because legal queries rely heavily on exact statutory terms (`Section 74`, `Section 56`, `no-dues certificate`, `ex facie time-barred`).

**Mini GraphRAG (12 public records including `statute-contract-extract`, evaluated on `Q01`, `Q03`, `Q09`):** Both Graph Off and Graph On achieved **Doc Recall@5 = 1.0000**, **Doc MRR@5 = 0.7778**, **Passage Recall@5 = 0.6667**, **Passage MRR@5 = 0.5000**. Scores were unchanged because the relevant judgments/statutes were already retrieved inside the top-3 Hybrid results; examined paths such as `sc-7e4e483983b04ca5 → law:sec_74 → statute-contract-extract` remain valuable for auditability and cross-referencing.

## 4. Task 3 — Trained Passage Reranker & Ablation
- **Dataset (`artifacts/task3/checked_relevance_pairs.jsonl`):** **64 checked pairs**, **16 distinct questions** across **16 `train` case families**, **32 TF-IDF hard negatives** from distinct `train` families, **4 complete held-out validation families** (16 rows). Automated leakage check **PASSED** (43 forbidden docs, 40 forbidden families, 22 public reference text fingerprints checked).
- **Ablation (`vaidh/task3_reranker.py`):** Same 2-layer PyTorch MLP (`7 → 16 → 1`) over frozen MiniLM cosine + lexical features, seed 42, 120 epochs, AdamW `lr=0.015`. Only change: training loss (`pointwise_bce` vs. `pairwise_margin`, `margin=0.5`). Both scored **1.0000 validation MRR@5**; `pointwise_bce` was selected before public evaluation. Both were retrained on all 64 pairs and frozen before reranking the **exact same top-20 Hybrid pools** on `Q01`–`Q10`:

| Method | Doc Recall@5 | Doc MRR@5 | Passage Recall@5 | Passage MRR@5 |
| --- | ---: | ---: | ---: | ---: |
| Hybrid baseline | 1.0000 | 0.8583 | 0.6500 | **0.5700** |
| Hybrid + `pointwise_bce` | 1.0000 | **0.8667** | **0.7000** | 0.4783 |
| Hybrid + `pairwise_margin` | 1.0000 | **0.8667** | **0.7000** | 0.4367 |

**Analysis:** Both rerankers lifted `Q01`'s relevant doc `sc-796c056cd27c4167` from **rank #3 → #1** and raised **Passage Recall@5** (+0.05), but lowered **Passage MRR@5** because 64 training pairs are insufficient to reliably distinguish the exact anchor chunk from sibling chunks in the same judgment.

## 5. Task 4 — Claim Verification & Contextual Meeting Classifier
- **Part 1 (`vaidh/task4_evidence.py`):** Dynamic PDF extraction compares Client A's `petition.pdf` (`partial_payment_asserted`, `INR 80,000`, `missing`) against `response_v1.pdf` (`full_payment_asserted`, `INR 480,000`, `28 March 2026`) and `response_v2.pdf` (`30 March 2026`). Across `C01`–`C09`: **Accuracy = 1.0000 (9/9)**, **False Acceptance Rate = 0.0000 (0/6)**, **Supported accepted = 3/3**, `needs_review = 0`, including `C03`/`C04` counterfactual date rejection and `C07` cross-matter isolation block. *Limitation:* rule-based checking handles explicit numbers/dates/negations well but would require an NLI model for subtle paraphrases.
- **Part 2 (`vaidh/task4_meetings.py`):** Fine-tuned `distilbert-base-uncased` top-2 transformer layers (`layer.4`, `layer.5`) + 12-label head (**14.8M / 67.0M** trainable params) on 80 `train` meetings (3,893 spans) with surrounding context (prev 90 / next 60 chars, `max_len=112`), selecting epoch 4 purely on `dev` (`dev_macro_f1 = 0.8245`):
  - **Public Eval (10 meetings, 337 spans):** Initial baseline **macro-F1 = 0.0070** (acc `0.0386`) → Fine-tuned **macro-F1 = 0.8393 (+0.8323)**, accuracy **0.8338**.
  - Strongest roles: `LEGAL_REFERENCE` (`1.0000`), `SCHEDULED_EVENT` (`1.0000`), `RISK` (`0.9655`). Hardest role: `DOCUMENT_STATUS` (`0.3810`, 16 spans), often confused with `FACT` statements describing document contents.
  - Client A structured minutes (`artifacts/task4/client_a_minutes.json`) preserve source spans, `"not stated"` assignees/deadlines, separate tentative `RECOMMENDATION` items (7), and flag later revision/cancellation cues.

## 6. Task 5 — Dependability, Isolation & Latency/RAM Benchmark
- **Isolation & revision (`vaidh/task5_dependability.py`):** Under Client B (`matter-b`), `INV-2026-017` returns only Malabar Trading / Coastal Devices PDFs — **zero exposure of `A-CEDAR-741` or Client A's text**. Attempting to read `client_a_meeting.txt` as `matter-b` raises `AccessDeniedError`. Simulated missing-PDF and missing-model errors return structured `{stage, message, detail}` JSON diagnostics.
- **Optimization benchmark (3 repeats × 10 public queries over 1M words, same CPU):**

| Mode | Mean (ms) | Median (ms) | Peak RSS (MiB) | Doc MRR@5 |
| --- | ---: | ---: | ---: | ---: |
| Before (uncached live Hybrid RRF) | 40.96 | 38.78 | 675.97 | 0.8583 |
| After (matter- & version-scoped cache) | **4.12** | **0.39** | 676.02 | 0.8583 |

Mean latency dropped **89.9%** with identical retrieval quality (**kept**). At 10×–100× corpus growth, exact dense matrix multiplication (`embeddings @ q`) and Python BM25 scoring would bottleneck first alongside float32 embedding RAM; approximate vector indexing (FAISS HNSW/IVF), inverted-index search (Lucene/FTS5), and a GPU for batch indexing/transformer inference would address growth.
