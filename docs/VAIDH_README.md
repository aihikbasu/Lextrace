# Vaidh — Applied AI Developer Assignment (Exploration Lab, IIT Kanpur)

Local legal document, search, evidence-review, and meeting-understanding application built with **Python 3.11**, **Streamlit**, **PyMuPDF**, **EasyOCR**, **BM25Okapi**, **Sentence-Transformers (`all-MiniLM-L6-v2`)**, **NetworkX**, and **PyTorch / DistilBERT (`distilbert-base-uncased`)**.

No paid APIs, GPUs, or external logins are required. All paths are relative to the student-pack root (`Applied_AI_Student_Pack/`).

---

## 1. Quick Start (Fresh Environment)

```powershell
# 1. Create & activate a virtual environment (do not include .venv in submission ZIP)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the Streamlit web application (uses pre-generated artifacts/)
streamlit run app.py
```

The app opens locally at `http://localhost:8501`.

### Hardware & First-Run Downloads
- Tested on **Windows 10/11, 12-core CPU, Python 3.11.9, no GPU**.
- First-run downloads (cached automatically locally):
  - EasyOCR English & Hindi recognition weights (~150 MB)
  - `sentence-transformers/all-MiniLM-L6-v2` (~90 MB)
  - `distilbert-base-uncased` (~260 MB)

---

## 2. Supplied Data Layout

All original datasets stay unmodified under `data/`:
- `data/clean_corpus/documents.jsonl` (244 records / 1,000,000 words) & `splits.jsonl`
- `data/raw_pdfs/` (4 required public sample pages + Hindi duplicate PDF)
- `data/matters/matter-a/` (Client A: `petition.pdf`, `response_v1.pdf`, `response_v2.pdf`)
- `data/matters/matter-b/` (Client B: `private_note.pdf`, `response.pdf`)
- `data/meetings/` (`train.jsonl` 80, `dev.jsonl` 10, `public_eval.jsonl` 10, `.txt` transcripts, `label_schema.json`)
- `data/evaluation/` (`retrieval_queries.jsonl`, `retrieval_reference_passages.jsonl`)
- `data/references/` (`ocr_ground_truth.jsonl`, `review_example.json`, `claim_checks.jsonl`)

---

## 3. Reproducing Every Stage & Model

To reproduce **all five tasks** from scratch:

```powershell
python scripts/run_all.py
```

Or run individual stages:

| Task | Command | Key Outputs Saved |
| --- | --- | --- |
| Task 1 (PDF/OCR/CER/NER/Dedup/Chunking) | `python -m vaidh.task1_ingest` | `artifacts/task1/task1_results.json`, `corpus_chunks.jsonl` (5,617 chunks), `previews/` |
| Task 2 (BM25 + Dense + Hybrid + GraphRAG) | `python -m vaidh.task2_search --build` | `artifacts/task2/bm25_index.pkl`, `dense_embeddings.npy`, `knowledge_graph.pkl`, `task2_results.json`, `hybrid_pools_top20.json` |
| Task 3 (64-pair curation, ablation & eval) | `python -m vaidh.task3_reranker` | `artifacts/task3/checked_relevance_pairs.jsonl`, `reranker_pointwise_bce.pt`, `reranker_pairwise_margin.pt`, `task3_results.json` |
| Task 4 Part 1 (Comparison & claims C01–C09) | `python -m vaidh.task4_evidence` | `artifacts/task4/comparison_v1.json`, `comparison_v2.json`, `claim_checks_results.json` |
| Task 4 Part 2 (DistilBERT 12-role meetings) | `python -m vaidh.task4_meetings` | `artifacts/task4/meeting_model/`, `meeting_eval_results.json`, `public_eval_predictions.jsonl`, `client_a_minutes.json` |
| Task 5 (Isolation, revision, bench, failures) | `python -m vaidh.task5_dependability` | `artifacts/task5/task5_results.json` |

### Resetting the Demo
To clear cached search results or regenerate fresh artifacts:
```powershell
Remove-Item -Recurse -Force artifacts\cache\*
```

---

## 4. Key Assumptions, Limitations & Unfinished Work

- **NER evaluation (`vaidh/task1_ingest.py`):** Rule-based legal NER (`AMOUNT`, `DATE`, `LAW_REF`, `INVOICE_REF`, `ORG_PARTY`). The initial saved run scored against 4 sample entities (Recall 1.00, Precision 0.40 due to 6 real unannotated entities on `petition.pdf`); `vaidh/task1_ingest.py` has been updated with the complete 10-entity reference list for reruns.
- **Hindi native PDF extraction:** `statute_contract_source_hi.pdf` p. 2 exhibits Devanagari glyph-order corruption under PyMuPDF native extraction (e.g., `नहीं` → `िहीं`). OCR is used for image scans; a Devanagari-aware PDF font-cmap fix is noted as future work.
- **Reranker dataset size:** 64 checked train-only pairs (16 questions across 16 `train` families, 32 hard negatives, 4 held-out validation families). Doc MRR@5 improved slightly (`0.8583 → 0.8667`), while passage MRR@5 dipped (`0.5700 → 0.4783`).
- **Meeting classifier:** Fine-tuned DistilBERT top-2 transformer layers (`layer.4`, `layer.5`) + 12-label head (`14.8M / 67.0M` trainable params) for CPU efficiency. `DOCUMENT_STATUS` (F1 `0.3810`) remains the hardest class due to overlap with `FACT` statements about documents.
- **Libraries & AI assistance:** Built with open-source libraries listed in `requirements.txt`. AI coding assistance was used for scaffolding, modular implementation, and documentation; all code, metrics, and error analyses were executed and verified locally on the supplied data.
