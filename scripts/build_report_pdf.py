"""Generate a crisp, strictly <=2-page TECHNICAL_REPORT.pdf from real artifact metrics."""
from __future__ import annotations

from pathlib import Path
import pymupdf

PACK_ROOT = Path(__file__).resolve().parent.parent

HTML = """
<!DOCTYPE html>
<html>
<head>
<style>
  body { font-family: sans-serif; font-size: 8.4pt; line-height: 1.32; color: #1e293b; }
  h1 { font-size: 14.5pt; color: #0f172a; margin: 0 0 2pt 0; border-bottom: 2.2pt solid #b45309; padding-bottom: 3pt; }
  .subtitle { font-size: 8.2pt; color: #475569; margin-bottom: 8pt; }
  h2 { font-size: 9.8pt; color: #1e3a5f; margin: 8pt 0 3pt 0; border-bottom: 0.7pt solid #cbd5e1; padding-bottom: 1.5pt; }
  p { margin: 2.5pt 0 4pt 0; }
  ul { margin: 2pt 0 4pt 14pt; padding: 0; }
  li { margin-bottom: 2pt; }
  table { width: 100%; border-collapse: collapse; margin: 4pt 0 5pt 0; font-size: 7.9pt; }
  th { background-color: #1e3a5f; color: #ffffff; text-align: left; padding: 3pt 5pt; font-weight: bold; }
  td { border-bottom: 0.5pt solid #cbd5e1; padding: 2.6pt 5pt; }
  tr.alt td { background-color: #f8fafc; }
  code { font-family: monospace; font-size: 7.6pt; background-color: #f1f5f9; padding: 0.5pt 2pt; }
  .note { background-color: #f8fafc; border-left: 2.5pt solid #b45309; padding: 3.5pt 6pt; margin: 4pt 0; font-size: 8pt; }
</style>
</head>
<body>
<h1>Vaidh — Applied AI Legal Workspace: Technical Report</h1>
<p class="subtitle">Exploration Lab, IIT Kanpur &bull; Individual Submission &bull; CPU-Local (Python 3.11, 12-Core CPU, Zero Paid APIs)</p>

<h2>1. System Overview</h2>
<p><b>Vaidh</b> is a local Streamlit web application combining PDF/OCR ingestion, full-corpus legal retrieval with mini GraphRAG, a trained passage reranker, dynamic evidence comparison and claim checking, and a fine-tuned contextual meeting-role classifier. All 244 public corpus records (1,000,000 words, 5,617 overlapping chunks) are shared; client files, meeting transcripts, generated minutes, and scoped caches stay strictly isolated between <code>matter-a</code> and <code>matter-b</code> via <code>vaidh/isolation.py</code>.</p>

<h2>2. Task 1 — Ingestion, OCR, Deduplication &amp; Corpus Chunking</h2>
<ul>
  <li><b>OCR evaluation (EasyOCR, synthetic scans):</b> English <code>controlled-ocr-en</code> achieved exact &amp; ws-norm <b>CER = 0.0063</b> (all 3 <code>not</code> negations and numbers preserved). Hindi <code>controlled-ocr-hi</code> achieved exact CER = <b>0.1042</b>, ws-norm CER = <b>0.0977</b> (all 4 <code>नहीं</code> negations and numeric values preserved; CER arose mainly from ASCII vs. Devanagari digits such as <code>4,80,000 &rarr; ४,८०,०००</code> and <code>। &rarr; |</code>).</li>
  <li><b>Native PDF trap caught:</b> PyMuPDF native extraction on <code>statute_contract_source_hi.pdf</code> p.2 showed Devanagari glyph-order corruption (<code>नहीं &rarr; िहीं</code>), reinforcing visual page checks before trusting extracted text.</li>
  <li><b>NER &amp; deduplication:</b> Rule-based legal NER on Client A's <code>petition.pdf</code> (10 checked entities) achieved <b>P = 1.0000, R = 1.0000, F1 = 1.0000</b> (unseen entity phrasings/names would require a learned NER model). SHA-256 matched both Hindi Contract Act PDFs (<code>99f550c8…</code>, <code>duplicate_alias_detected</code>). Client A's <code>v1</code> reply stays linked with a superseded notice after selecting <code>v2</code>.</li>
  <li><b>Chunking:</b> All <b>244 records / 1,000,000 words</b> split into <b>5,617 chunks</b> (220 words, 40-word overlap) preserving zero-based Unicode code-point offsets.</li>
</ul>

<h2>3. Task 2 — Full-Corpus Search &amp; Mini GraphRAG</h2>
<p>Sparse (<code>BM25Okapi</code>), Dense (<code>all-MiniLM-L6-v2</code>), and Hybrid (RRF, <i>k</i>=60) each index all 244 records / 1M words / 5,617 chunks. Null filters mean no filter (preserving <code>statute-contract-extract</code> on Q09); Q10 is auto-derived from <code>petition.pdf</code>. Fixed matching rule: doc-level exact <code>document_id</code> (deduplicated before top-5); passage-level same <code>document_id</code> with overlap &ge;20% of ref span or &ge;80 chars.</p>
<table>
  <tr><th>Method</th><th>Doc Recall@5</th><th>Doc MRR@5</th><th>Passage Recall@5</th><th>Passage MRR@5</th></tr>
  <tr><td>Sparse (BM25Okapi)</td><td><b>1.0000</b></td><td><b>0.9250</b></td><td><b>0.8000</b></td><td><b>0.6667</b></td></tr>
  <tr class="alt"><td>Dense (all-MiniLM-L6-v2)</td><td>1.0000</td><td>0.8167</td><td>0.7500</td><td>0.6033</td></tr>
  <tr><td>Hybrid (RRF, k=60)</td><td>1.0000</td><td>0.8583</td><td>0.6500</td><td>0.5700</td></tr>
</table>
<p><b>Analysis:</b> BM25 led because queries contain exact statutory terms (<code>Section 74</code>, <code>Section 56</code>, <code>no-dues certificate</code>, <code>ex facie time-barred</code>) where general-domain MiniLM embeddings are less sharp. On the 12-record <b>mini Knowledge Graph</b> (<code>Q01, Q03, Q09</code>), Graph Off and Graph On both scored <b>Doc Recall@5 = 1.0000, Doc MRR@5 = 0.7778</b> (Passage R@5 = 0.6667, MRR@5 = 0.5000): relevant sources were already inside the top-3 base results, while paths such as <code>sc-7e4e483983b04ca5 &rarr; law:sec_74 &rarr; statute-contract-extract</code> add verifiable audit links.</p>

<h2>4. Task 3 — Trained Passage Reranker &amp; Ablation</h2>
<p>Curated <b>64 checked train-only pairs</b> (16 distinct questions across 16 <code>train</code> families, <b>32 TF-IDF hard negatives</b> from other train families, 4 held-out validation families / 16 rows). Automated audit <code>assert_no_public_leakage()</code> <b>PASSED</b> (43 forbidden docs, 40 forbidden families, 22 reference-passage fingerprints checked).</p>
<p><b>Ablation:</b> Identical 2-layer PyTorch MLP (<code>7&rarr;16&rarr;1</code>) over MiniLM cosine + lexical features, seed 42, 120 epochs, AdamW <code>lr=0.015</code>. Single change: loss objective (<code>pointwise_bce</code> vs. <code>pairwise_margin</code>, margin 0.5). Both reached validation MRR@5 = <b>1.0000</b>; <code>pointwise_bce</code> was selected before public eval. Both were retrained on all 64 pairs and frozen before reranking the exact same top-20 Hybrid pools (Q01–Q10):</p>
<table>
  <tr><th>Method (Same Top-20 Hybrid Pool)</th><th>Doc Recall@5</th><th>Doc MRR@5</th><th>Passage Recall@5</th><th>Passage MRR@5</th></tr>
  <tr><td>Hybrid baseline</td><td>1.0000</td><td>0.8583</td><td>0.6500</td><td><b>0.5700</b></td></tr>
  <tr class="alt"><td>Hybrid + pointwise_bce (val-selected)</td><td>1.0000</td><td><b>0.8667</b></td><td><b>0.7000</b></td><td>0.4783</td></tr>
  <tr><td>Hybrid + pairwise_margin</td><td>1.0000</td><td><b>0.8667</b></td><td><b>0.7000</b></td><td>0.4367</td></tr>
</table>
<p class="note"><b>Tradeoff observed:</b> Both rerankers moved Q01's relevant doc <code>sc-796c056cd27c4167</code> from <b>rank #3 &rarr; #1</b> and improved Passage Recall@5 (+0.05), but lowered Passage MRR@5 because 64 training pairs are insufficient to reliably outrank sibling chunks within the same long judgment.</p>

<h2>5. Task 4 — Claim Verification &amp; Contextual Meeting Role Classifier</h2>
<p><b>Part 1 (Dynamic Comparison &amp; Claims):</b> Extracted payment fields directly from selected PDFs (no hardcoded values). Client A's petition asserts <code>partial_payment_asserted</code>, <code>INR 80,000</code>, date <code>missing</code>; <code>response_v1</code> asserts <code>full_payment_asserted</code>, <code>INR 480,000</code>, <code>28 March 2026</code>; <code>response_v2</code> changes the date to <code>30 March 2026</code>. Across <code>C01–C09</code>: <b>Accuracy = 1.0000 (9/9)</b>, <b>False Acceptance Rate = 0.0000 (0/6)</b>, <b>Supported accepted = 3/3</b>, <code>needs_review = 0</code> (correctly handling C03/C04 counterfactual dates and blocking C07 cross-matter access). <i>Limitation:</i> rule-based checks rely on explicit numeric/negation/attribution cues; implicit paraphrases would require an NLI model.</p>
<p><b>Part 2 (DistilBERT 12-Role Classifier):</b> Fine-tuned <code>distilbert-base-uncased</code> top-2 layers (<code>layer.4, layer.5</code>) + 12-label head (<b>14.8M / 67.0M</b> trainable params) on 80 <code>train</code> meetings (3,893 spans) with surrounding context (prev 90 / next 60 chars, <code>max_len=112</code>). Best epoch selected purely on 10 <code>dev</code> meetings (epoch 4, <code>dev macro-F1 = 0.8245</code>). On the 10 held-out <code>public_eval</code> meetings (337 spans):</p>
<table>
  <tr><th>Model (Same Architecture, Spans &amp; Context)</th><th>Macro-F1 (12 roles)</th><th>Accuracy</th><th>Strongest Roles</th><th>Hardest Role</th></tr>
  <tr><td>Initial baseline (unfinetuned 12-label head)</td><td>0.0070</td><td>0.0386</td><td>—</td><td>—</td></tr>
  <tr class="alt"><td><b>Fine-tuned DistilBERT (epoch 4)</b></td><td><b>0.8393 (+0.8323)</b></td><td><b>0.8338</b></td><td>LEGAL_REF (1.00), SCHED_EVENT (1.00), RISK (0.97)</td><td>DOCUMENT_STATUS (0.38, n=16)</td></tr>
</table>
<p>Client A structured minutes (<code>artifacts/task4/client_a_minutes.json</code>) link every entry to its transcript span, preserve <code>"not stated"</code> for missing assignees/deadlines, separate tentative <code>RECOMMENDATION</code> items (7) from active actions (8), and flag later revision/cancellation cues. <code>DOCUMENT_STATUS</code> was hardest due to overlap with <code>FACT</code> statements reporting document contents.</p>

<h2>6. Task 5 — Dependability, Client Isolation, Performance &amp; Scaling</h2>
<ul>
  <li><b>Client isolation &amp; failure handling:</b> Under Client B (<code>matter-b</code>), querying <code>INV-2026-017</code> returns only Malabar Trading / Coastal Devices PDFs with <b>zero exposure of <code>A-CEDAR-741</code></b>; attempting to access <code>client_a_meeting.txt</code> raises <code>AccessDeniedError</code>. Missing PDFs and unavailable model checkpoints return structured <code>{stage, message, detail}</code> JSON diagnostics without inventing answers.</li>
  <li><b>Optimization benchmark (3 repeats &times; 10 public queries = 30 requests/mode over 1M words, same CPU):</b></li>
</ul>
<table>
  <tr><th>Mode</th><th>Mean Latency (ms)</th><th>Median (ms)</th><th>Peak RSS (MiB)</th><th>Doc MRR@5</th><th>Decision</th></tr>
  <tr><td>Before (uncached live Hybrid RRF)</td><td>40.96</td><td>38.78</td><td>675.97</td><td>0.8583</td><td>Baseline</td></tr>
  <tr class="alt"><td><b>After (matter- &amp; version-scoped cache)</b></td><td><b>4.12 (&minus;89.9%)</b></td><td><b>0.39</b></td><td>676.02</td><td>0.8583</td><td><b>Kept</b></td></tr>
</table>
<p><b>Scaling analysis:</b> At 10&times;–100&times; corpus growth (~10M–100M words), exact dense matrix multiplication (<code>embeddings @ q</code>) and Python BM25 scoring would bottleneck first alongside float32 embedding RAM. Approximate vector indexing (FAISS HNSW/IVF), inverted-index search (Lucene/SQLite FTS5), and a GPU for batch embedding/DistilBERT inference would address growth cleanly.</p>

<h2>7. Reproducibility &amp; Disclosures</h2>
<p>Run <code>python scripts/run_all.py</code> to reproduce all five stages and <code>streamlit run app.py</code> to launch the UI. Dependencies are pinned in <code>requirements.txt</code>; AI coding assistance was used for scaffolding and modular drafting, and all experiments, metrics, and error analyses were executed and verified locally on the supplied pack. No paid APIs or external accounts are required.</p>
</body>
</html>
"""

def main() -> None:
    out_pdf = PACK_ROOT / "TECHNICAL_REPORT.pdf"
    writer = pymupdf.DocumentWriter(str(out_pdf))
    mediabox = pymupdf.paper_rect("a4")
    where = mediabox + (36, 32, -36, -30)
    story = pymupdf.Story(html=HTML)
    more = 1
    pages = 0
    while more:
        dev = writer.begin_page(mediabox)
        more, _ = story.place(where)
        story.draw(dev)
        writer.end_page()
        pages += 1
    writer.close()
    print(f"Generated {out_pdf.name} ({pages} page(s), {out_pdf.stat().st_size:,} bytes)")
    assert pages <= 2, f"Technical report exceeded 2 pages: {pages}"

if __name__ == "__main__":
    main()
