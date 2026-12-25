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

## License

MIT
