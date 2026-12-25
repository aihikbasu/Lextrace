<div align="center">
  <img src="docs/assets/hero_banner.jpg" alt="LexTrace — Citation-Grounded Multilingual Legal AI" width="100%" />

  <br/><br/>

  [![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/downloads/)
  [![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
  [![SQLite FTS5](https://img.shields.io/badge/SQLite-FTS5_BM25-003B57?style=for-the-badge&logo=sqlite&logoColor=white)](https://www.sqlite.org/fts5.html)
  [![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
  [![Tests](https://img.shields.io/badge/Tests-21%2F21_Passing-10B981?style=for-the-badge&logo=pytest&logoColor=white)](https://github.com/aihikbasu/Lextrace)
  [![License: MIT](https://img.shields.io/badge/License-MIT-F59E0B?style=for-the-badge)](https://github.com/aihikbasu/Lextrace)

  <p align="center">
    <b>Citation-grounded multilingual legal document intelligence — built for Devanagari-safe OCR, adaptive hybrid retrieval, symbolic + neural claim verification, and contextual meeting understanding.</b>
  </p>

  <p align="center">
    <a href="#-architecture">Architecture</a> •
    <a href="#-verified-benchmarks">Benchmarks</a> •
    <a href="#-core-novelties">Core Novelties</a> •
    <a href="#-quick-start">Quick Start</a> •
    <a href="#-repository-structure">Structure</a>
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

Every stage operates behind **hard multi-tenant boundaries** (`lextrace.isolation`) covering documents, meeting transcripts, generated minutes, and tenant/version-scoped caches.

---

## ✨ Core Novelties

| # | Module | What It Solves |
| :---: | --- | --- |
| **1** | `lextrace.ingestion` | **Devanagari-Safe OCR Integrity** — Detects broken legacy Hindi PDF font cmaps, auto-routes corrupted/scanned pages to EasyOCR, applies reversible Devanagari↔ASCII digit/danda normalization (`४,८०,०००` → `4,80,000`, `हैI` → `है।`, `2O26` → `2026`), and raises negation/amount safety alarms (`not` / `नहीं`). |
| **2** | `lextrace.retrieval` | **SQLite FTS5 + Adaptive Weighted RRF** — Disk-backed, thread-safe FTS5 BM25 store supporting incremental inserts, dehyphenated compound legal terms (`time-barred` → `"time barred" OR "timebarred"`), quoted statutory phrase clauses (`"section 74"`), density-aware query intent classification, and optional min-max score-blended fusion. |
| **3** | `lextrace.verify` | **Hybrid NLI + Symbolic Claim Verifier** — Three-stage verifier: (0) tenant isolation before reading text, (1) canonical currency/ISO-date/attribution/missing-date/scope checks, and (2) pluggable Cross-Encoder NLI (`cross-encoder/nli-deberta-v3-small`) with **calibrated abstention** returning `needs_review` instead of guessing. |
| **4** | `lextrace.meetings` | **LoRA + Class-Weighted FocalLoss Classifier** — Targets minority-role bottlenecks (`DOCUMENT_STATUS` vs. `FACT`) using smoothed inverse-sqrt class weights, `FocalLoss(gamma=2.0)`, speaker/discourse-position context formatting, optional PEFT LoRA adapters, and stem-aware revision/cancellation detection in structured minutes. |

---

## 🚀 Quick Start

```powershell
git clone https://github.com/aihikbasu/Lextrace.git
cd Lextrace

python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Core package + tests
pip install -e ".[dev]"
python scripts/generate_synthetic_fixtures.py
pytest -v

# Optional: OCR, neural retrieval, NLI & LoRA training dependencies
pip install -e ".[ml,dev]"
```

> **Data Policy:** This repository contains **zero private or third-party restricted datasets**. Use public sources (e.g., [India Code](https://www.indiacode.nic.in) statutory Acts, public court judgments) or run `scripts/generate_synthetic_fixtures.py` to generate fictional test PDFs and meeting transcripts locally.

---

## 📂 Repository Structure

```text
Lextrace/
├── docs/
│   ├── assets/                # Hero banner, architecture diagram & benchmark card
│   ├── TECHNICAL_REPORT.pdf   # 2-page technical report
│   └── VAIDH_README.md        # Legacy end-to-end app guide
├── src/lextrace/
│   ├── config.py              # Paths & tenant defaults
│   ├── isolation.py           # Tenant access control & scoped JSON caching
│   ├── ingestion/             # Novelty #1: Devanagari corruption guard & normalizer
│   ├── retrieval/             # Novelty #2: SQLite FTS5 store & adaptive weighted RRF
│   ├── verify/                # Novelty #3: Symbolic + Neural NLI verifier w/ abstention
│   └── meetings/              # Novelty #4: FocalLoss, LoRA & structured minutes
├── scripts/
│   └── generate_synthetic_fixtures.py
├── tests/                     # 21/21 passing unit tests
├── app.py                     # Interactive Streamlit legal AI workspace
└── pyproject.toml
```

---

<div align="center">
  <sub>Built with ❤️ by <a href="https://github.com/aihikbasu"><b>Aihik Basu</b></a> • Licensed under the MIT License</sub>
</div>
