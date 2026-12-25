<div align="center">
  <img src="docs/assets/hero_banner.jpg" alt="LexTrace — Citation-Grounded Multilingual Legal AI" width="100%" />

  <br/><br/>

  [![Live Demo](https://img.shields.io/badge/Live_Demo-Streamlit_Cloud-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://lextrace-lzkijcu7escfa6dkcnqtjd.streamlit.app/)
  [![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/downloads/)
  [![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
  [![FastAPI](https://img.shields.io/badge/FastAPI-Microservice-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
  [![SQLite FTS5](https://img.shields.io/badge/SQLite-FTS5_BM25-003B57?style=for-the-badge&logo=sqlite&logoColor=white)](https://www.sqlite.org/fts5.html)
  [![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)
  [![License: MIT](https://img.shields.io/badge/License-MIT-F59E0B?style=for-the-badge)](https://github.com/aihikbasu/Lextrace)

  <p align="center">
    <b>Citation-grounded multilingual legal AI — combining Devanagari-safe OCR, bilingual SQLite FTS5 &amp; Temporal GraphRAG, cryptographic citation drift detection, adversarial NLI verification, and LoRA meeting understanding.</b>
  </p>

  <p align="center">
    <a href="https://lextrace-lzkijcu7escfa6dkcnqtjd.streamlit.app/"><b>🚀 Try Live Demo</b></a> •
    <a href="#-verified-benchmarks">Benchmarks</a> •
    <a href="#-architecture">Architecture</a> •
    <a href="#-all-9-engineering-novelties">9 Novelties</a> •
    <a href="#-quick-start">Quick Start</a> •
    <a href="#-docker--api">Docker &amp; API</a>
  </p>
</div>

---

## 📊 Verified Benchmarks

<p align="center">
  <img src="docs/assets/benchmarks_card.jpg" alt="LexTrace Verified Benchmark Highlights" width="100%" />
</p>

### 1. Devanagari-Aware PDF/OCR Integrity (`lextrace.ingestion.normalizer`)

| Scan / Test Case | Before (ws-norm CER) | After Normalizer | Change | Numbers OK | Negations OK |
| --- | ---: | ---: | ---: | :---: | :---: |
| English OCR scan | `0.0063` | `0.0063` | `0.0%` | ✅ | ✅ |
| Hindi OCR scan | `0.0977` | **`0.0130`** | **`-86.7%`** | ✅ | ✅ |

- **Corruption Detector:** **4 / 4 accurate** — caught **38 illegal leading short-`i` matras** (`िहीं`, `िून्`, `विवित`) on legacy-encoded Hindi statutory PDF text and auto-routed to EasyOCR.

### 2. SQLite FTS5 + Query-Aware Adaptive Hybrid Retrieval (`lextrace.retrieval`)

Benchmarked across 10 legal evaluation queries on **244 records / 1,000,000 words / 5,617 chunks** (`FTS5` index built in **`0.43s`**, **`14.4 MB`** on disk):

| Retriever | Doc R@5 | Doc MRR@5 | Passage R@5 | Passage MRR@5 | Mean Sparse Latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed Hybrid RRF (`BM25Okapi + Dense`) | `1.0000` | `0.8583` | `0.6500` | `0.5700` | `22.73 ms` |
| **SQLite FTS5 BM25 only** *(Porter + Unicode61)* | `1.0000` | **`0.9333`** | **`0.8000`** | **`0.6833`** | **`13.74 ms` (-39.6%)** |
| **Adaptive Hybrid (`FTS5 + Dense + Q-RRF`)** | `1.0000` | **`0.8833`** *(+0.025)* | **`0.8000`** *(+0.150)* | **`0.6533`** *(+0.083)* | **`13.74 ms`** |

---

## 🏗 Architecture

<p align="center">
  <img src="docs/assets/architecture_diagram.jpg" alt="LexTrace Pipeline Architecture" width="100%" />
</p>

Every stage runs behind **hard multi-tenant boundaries** (`lextrace.isolation`) covering documents, graph nodes, meeting transcripts, generated minutes, citation ledgers, and scoped caches.

---

## ✨ All 9 Engineering Novelties

| # | Novelty | Module | Key Capability |
| :---: | --- | --- | --- |
| **1** | **Devanagari-Safe OCR Integrity** | `lextrace.ingestion.normalizer` | Detects legacy font-cmap glyph corruption, auto-routes to EasyOCR, normalizes `४,८०,००० → 4,80,000`, `हैI → है।`, `2O26 → 2026`, and raises negation/amount safety alarms. |
| **2** | **SQLite FTS5 + Adaptive Weighted RRF** | `lextrace.retrieval.fts5_store` & `adaptive_hybrid` | Disk-backed, thread-safe BM25 store with incremental inserts, dehyphenated legal terms (`time-barred`), quoted statutory phrases (`"section 74"`), density-aware query intent, and score-blended RRF. |
| **3** | **Hybrid NLI + Symbolic Claim Verifier** | `lextrace.verify.hybrid_verifier` | Stage 0 tenant isolation → Stage 1 canonical numeric/ISO-date/attribution/scope checks → Stage 2 Cross-Encoder NLI with **calibrated abstention** (`needs_review`). |
| **4** | **LoRA + FocalLoss Meeting Classifier** | `lextrace.meetings` | Inverse-sqrt class weights + `FocalLoss(gamma=2.0)`, speaker/discourse-position context formatting, optional PEFT LoRA adapters, and stem-aware revision detection in minutes. |
| **5** | **Cryptographic Citation Ledger & Drift Detector** | `lextrace.verify.citation_ledger` | Tamper-evident SHA-256 hash-chained JSONL ledger detecting silent edits and auto-classifying `v1 → v2` drift with exact `changed_amounts` / `changed_dates` diffs. |
| **6** | **Temporal Legal Knowledge Graph** | `lextrace.retrieval.temporal_graph` | Valid-time `[effective_from, effective_to]` MultiDiGraph preventing anachronistic citations to later amendments or overruled holdings while enforcing tenant isolation. |
| **7** | **Adversarial Red-Team Suite** | `lextrace.verify.redteam` | 18 synthetic adversarial claims across 6 categories (10× rupee spoofs, date drift, attribution inflation, omissions, cross-tenant attacks) enforcing **FAR = `0.0`** & **0 leaks**. |
| **8** | **FastAPI Microservice + Docker** | `lextrace.api.server` | REST endpoints (`/health`, `/v1/normalize`, `/v1/verify`, `/v1/redteam`, `/v1/minutes`) with OpenAPI docs and mandatory `X-Tenant-ID` isolation header. |
| **9** | **Bilingual (HI ↔ EN) Retrieval** | `lextrace.retrieval.crosslingual` | Script detection, 30-term Hindi→English statutory lexicon bridge for zero-latency FTS5 search, plus lazy-loaded `intfloat/multilingual-e5-small` dense encoder. |

---

## 🚀 Quick Start

```powershell
git clone https://github.com/aihikbasu/Lextrace.git
cd Lextrace

python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install core + dev tests
pip install -e ".[dev]"
python scripts/generate_synthetic_fixtures.py
pytest -v

# Launch the interactive 100% synthetic demo UI (Streamlit Cloud ready!)
streamlit run demo_app.py

# Optional extras: ML (OCR, NLI, LoRA, E5) and FastAPI microservice
pip install -e ".[ml,api,dev]"
```

---

## 🐳 Docker & API

```powershell
docker compose up --build
# OpenAPI interactive docs: http://localhost:8000/docs
```

---

## 📂 Repository Structure

```text
Lextrace/
├── docs/
│   ├── assets/                # Hero banner, architecture diagram & benchmark card
│   └── TECHNICAL_REPORT.pdf   # 2-page technical report
├── src/lextrace/
│   ├── config.py              # Paths & tenant defaults
│   ├── isolation.py           # Tenant access control & scoped JSON caching
│   ├── ingestion/             # #1 Devanagari corruption guard & normalizer
│   ├── retrieval/             # #2 FTS5 & adaptive RRF • #6 Temporal Graph • #9 Bilingual
│   ├── verify/                # #3 Symbolic + NLI • #5 Citation Ledger • #7 Red-Team
│   ├── meetings/              # #4 FocalLoss, LoRA & revision-aware minutes
│   └── api/                   # #8 FastAPI microservice (X-Tenant-ID)
├── scripts/
│   └── generate_synthetic_fixtures.py
├── tests/                     # Full automated unit-test suite
├── demo_app.py                # Standalone Streamlit Cloud demo (synthetic data)
├── Dockerfile
├── docker-compose.yml
└── pyproject.toml
```

> **Data Policy:** This repository contains **zero private or third-party restricted datasets**. All demo fixtures are 100% original and fictional.

---

<div align="center">
  <sub>Built with ❤️ by <a href="https://github.com/aihikbasu"><b>Aihik Basu</b></a> • Licensed under the MIT License</sub>
</div>
