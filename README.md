# LexTrace — Citation-Grounded Multilingual Legal AI

[![CI](https://github.com/aihikbasu/Lextrace/actions/workflows/ci.yml/badge.svg)](https://github.com/aihikbasu/Lextrace/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](https://github.com/aihikbasu/Lextrace)

A modular, multi-tenant legal document intelligence framework combining:
1. **Devanagari-Aware PDF & OCR Integrity** — automatic Unicode/glyph-order corruption detection, EasyOCR fallback, reversible Devanagari↔ASCII digit/danda normalization, and negation-safety alarms (`not` / `नहीं`).
2. **Adaptive Hybrid Retrieval & Reranking** *(roadmap)* — SQLite FTS5 + FAISS HNSW + query-aware RRF weights + Cross-Encoder reranking with BM25-mined hard negatives.
3. **Hybrid NLI + Symbolic Claim Verification** *(roadmap)* — semantic entailment paired with exact numeric/date/attribution checks, version provenance (`v1 → v2`), and calibrated abstention.
4. **Contextual Meeting Role Classification** *(roadmap)* — LoRA + class-weighted sequence modeling for citation-linked meeting minutes.
5. **Strict Multi-Tenant Isolation** — hard tenant boundaries across documents, meeting transcripts, minutes, and scoped caches.

> **Data Policy:** This repository contains **zero private or third-party restricted datasets**. Use public sources (e.g., [India Code](https://www.indiacode.nic.in) statutory Acts, public court judgments) or run `python scripts/generate_synthetic_fixtures.py` to generate clean fictional test files locally.

## Quick Start

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest -v
```

For OCR, neural retrieval, and transformer training:

```powershell
pip install -e ".[ml,dev]"
```

## Architecture

```text
src/lextrace/
├── config.py                  # Paths & tenant defaults
├── isolation.py               # Tenant access control & scoped JSON caching
├── ingestion/
│   ├── normalizer.py          # Devanagari corruption detector & reversible normalizer
│   └── ocr_pipeline.py        # PyMuPDF native extraction + corruption-triggered EasyOCR fallback
├── retrieval/                 # [Next] SQLite FTS5 + FAISS HNSW + adaptive RRF
├── rerank/                    # [Next] Cross-Encoder + BM25 hard-negative mining
├── verify/                    # [Next] Hybrid NLI + symbolic claim verifier
└── meetings/                  # [Next] LoRA + class-weighted sequence-aware role classifier
```

## Benchmarks

### Novelty #1 — Devanagari-Aware PDF/OCR Integrity (`lextrace.ingestion.normalizer`)

| Test Case | Before (ws-norm CER) | After Normalizer | Change | Numbers OK | Negations OK |
| --- | ---: | ---: | ---: | :---: | :---: |
| English OCR scan | `0.0063` | `0.0063` | `0.0%` | Yes | Yes |
| Hindi OCR scan | `0.0977` | **`0.0130`** | **`-86.7%`** | **Yes** | **Yes** |

- **Corruption detector (`detect_pdf_text_corruption`):** 4/4 accurate on synthetic and statutory PDFs, catching 38 illegal leading short-`i` matras (`िहीं`, `िून्`, `विवित`) on legacy-encoded Hindi statutory PDF text and auto-routing to EasyOCR.

### Novelty #2 — SQLite FTS5 + Query-Aware Adaptive Hybrid Retrieval (`lextrace.retrieval`)

Benchmarked across 10 legal evaluation queries on **244 records / 1,000,000 words / 5,617 chunks** (`FTS5` index built in **0.43s**, **14.4 MB** on disk):

| Retriever | Doc R@5 | Doc MRR@5 | Passage R@5 | Passage MRR@5 | Mean Sparse Latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed Hybrid RRF (`BM25Okapi + Dense`) | `1.0000` | `0.8583` | `0.6500` | `0.5700` | `22.73 ms` |
| **SQLite FTS5 BM25 only (Porter + Unicode61)** | `1.0000` | **`0.9333`** | **`0.8000`** | **`0.6833`** | **`13.74 ms` (-39.6%)** |
| **Adaptive Hybrid (`FTS5 + Dense + Q-RRF`)** | `1.0000` | **`0.8833`** (+0.025) | **`0.8000`** (+0.150) | **`0.6533`** (+0.083) | **`13.74 ms`** |

### Novelty #3 — Hybrid NLI + Symbolic Claim Verifier (`lextrace.verify`)

Two-stage legal claim verification combining:
- **Stage 0 (Tenant Isolation):** Blocks cross-tenant citations *before* inspecting or exposing passage text.
- **Stage 1 (Symbolic Checks):** Canonical Devanagari/Indian-comma currency parsing (`४,८०,०००` == `480,000`), ISO/word/slash date normalization, court-vs-party attribution checks, missing-date denials, and public-authority scope guards.
- **Stage 2 (Neural NLI + Calibrated Abstention):** Pluggable Cross-Encoder NLI (`cross-encoder/nli-deberta-v3-small`) returning `supported`, `unsupported`, or `needs_review` when confidence or margin falls below threshold.

### Novelty #4 — LoRA + Class-Weighted Focal Loss Meeting Classifier (`lextrace.meetings`)

Targets the baseline DistilBERT minority-role bottleneck (`DOCUMENT_STATUS` F1 `0.38` vs. `LEGAL_REFERENCE` `1.00`):
- **Smoothed inverse-frequency weighting + `FocalLoss(gamma=2.0)`** (`losses.py`) to focus gradients on hard confusable boundaries.
- **Speaker- & discourse-position context formatting** + **optional PEFT LoRA adapters** (`classifier.py`) with revision/cancellation-aware structured minutes preserving `"not stated"` fields.

## License

MIT
