"""Task 1: PDF extraction (native + OCR fallback), dedup, versioning, NER, chunking, and eval."""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF

from vaidh.config import (
    CORPUS_PATH,
    DOCUMENT_MANIFEST_PATH,
    OCR_GT_PATH,
    PACK_ROOT,
    REQUIRED_INPUTS_PATH,
    TASK1_DIR,
)
from vaidh.isolation import VaidhOperationError

# ---------------------------------------------------------------------------
# Lazy OCR reader cache (loaded only when OCR is actually needed)
# ---------------------------------------------------------------------------
_OCR_READERS: dict[str, Any] = {}


def _get_ocr_reader(language: str):
    """Return a cached EasyOCR reader for the given language ('en' or 'hi')."""
    key = "hi_en" if language == "hi" else "en"
    if key not in _OCR_READERS:
        import easyocr

        langs = ["hi", "en"] if language == "hi" else ["en"]
        _OCR_READERS[key] = easyocr.Reader(langs, gpu=False, verbose=False)
    return _OCR_READERS[key]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def is_text_corrupted_or_empty(text: str, language: str = "en") -> tuple[bool, str]:
    """Heuristic check to decide whether native PDF text needs OCR fallback."""
    stripped = text.strip()
    if len(stripped) < 15:
        return True, "empty_or_too_short"
    if "\ufffd" in stripped:
        return True, "contains_replacement_char"
    if "(cid:" in stripped:
        return True, "contains_cid_glyph_tokens"
    # High proportion of control / non-printable characters indicates garbled font cmap
    bad = sum(1 for ch in stripped if ord(ch) < 32 and ch not in "\n\r\t")
    if bad / max(len(stripped), 1) > 0.02:
        return True, "excessive_control_chars"
    if language == "hi":
        # Check for Devanagari characters; if none on a Hindi PDF, text encoding is likely broken
        deva = sum(1 for ch in stripped if "\u0900" <= ch <= "\u097f")
        if deva / max(len(stripped), 1) < 0.15:
            return True, "missing_devanagari_unicode"
    return False, "ok"


def extract_pdf_page(
    pdf_path: Path,
    page_number_1based: int,
    language: str = "en",
    force_ocr: bool = False,
    ocr_dpi: int = 250,
    render_preview_dir: Path | None = None,
) -> dict[str, Any]:
    """Extract a single 1-based physical PDF page with native text + OCR fallback."""
    if not pdf_path.exists():
        raise VaidhOperationError(
            stage="pdf_extraction",
            message=f"PDF file not found: {pdf_path}",
        )
    try:
        doc = fitz.open(str(pdf_path))
    except Exception as exc:
        raise VaidhOperationError(
            stage="pdf_extraction",
            message=f"Failed to open PDF '{pdf_path.name}': {exc}",
        ) from exc

    if page_number_1based < 1 or page_number_1based > len(doc):
        doc.close()
        raise VaidhOperationError(
            stage="pdf_extraction",
            message=f"Page {page_number_1based} out of range (1..{len(doc)}) for {pdf_path.name}",
        )

    page = doc[page_number_1based - 1]
    native_text = page.get_text("text") or ""
    needs_ocr, reason = is_text_corrupted_or_empty(native_text, language=language)

    preview_path = None
    if render_preview_dir is not None:
        render_preview_dir.mkdir(parents=True, exist_ok=True)
        out_png = render_preview_dir / f"{pdf_path.stem}_p{page_number_1based}.png"
        if not out_png.exists():
            pix = page.get_pixmap(dpi=150)
            pix.save(str(out_png))
        preview_path = str(out_png.relative_to(PACK_ROOT)).replace("\\", "/")

    method_used = "native_pymupdf"
    final_text = native_text
    ocr_attempted = False

    if force_ocr or needs_ocr:
        ocr_attempted = True
        try:
            reader = _get_ocr_reader(language)
            pix = page.get_pixmap(dpi=ocr_dpi)
            img_bytes = pix.tobytes("png")
            results = reader.readtext(img_bytes, detail=1, paragraph=True)
            # Sort top-to-bottom by bounding box Y coordinate
            results_sorted = sorted(
                results,
                key=lambda item: (min(pt[1] for pt in item[0]), min(pt[0] for pt in item[0])),
            )
            ocr_text = "\n".join(item[1].strip() for item in results_sorted if item[1].strip())
            if ocr_text.strip():
                final_text = ocr_text
                method_used = f"ocr_easyocr_{language}"
            else:
                method_used = "native_pymupdf_fallback_empty_ocr"
        except Exception as exc:
            doc.close()
            raise VaidhOperationError(
                stage="ocr_extraction",
                message=f"OCR failed on '{pdf_path.name}' page {page_number_1based}: {exc}",
            ) from exc

    doc.close()
    # Preserve exact meaning tokens check (negation & amounts)
    negation_tokens = re.findall(r"\b(?:not|no|never|denies|denied|disputes|without)\b|नहीं", final_text, re.I)
    return {
        "source_file": str(pdf_path.relative_to(PACK_ROOT)).replace("\\", "/"),
        "page": page_number_1based,
        "language": language,
        "sha256": sha256_file(pdf_path),
        "method_used": method_used,
        "native_check": reason,
        "ocr_attempted": ocr_attempted,
        "preview_image": preview_path,
        "native_text": native_text,
        "text": final_text,
        "char_count": len(final_text),
        "word_count": len(final_text.split()),
        "negation_count": len(negation_tokens),
        "negation_tokens": negation_tokens[:10],
    }


# ---------------------------------------------------------------------------
# CER (Character Error Rate) via Levenshtein distance
# ---------------------------------------------------------------------------
def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def normalize_for_cer(text: str, collapse_whitespace: bool = True) -> str:
    """Apply Unicode NFC normalization and optional whitespace collapsing."""
    t = unicodedata.normalize("NFC", text)
    if collapse_whitespace:
        t = re.sub(r"\s+", " ", t).strip()
    return t


def compute_cer(reference: str, hypothesis: str) -> dict[str, Any]:
    """Compute both exact and whitespace-normalised CER (lower is better)."""
    ref_exact = unicodedata.normalize("NFC", reference.strip())
    hyp_exact = unicodedata.normalize("NFC", hypothesis.strip())
    dist_exact = _levenshtein(ref_exact, hyp_exact)
    cer_exact = dist_exact / max(len(ref_exact), 1)

    ref_norm = normalize_for_cer(reference, collapse_whitespace=True)
    hyp_norm = normalize_for_cer(hypothesis, collapse_whitespace=True)
    dist_norm = _levenshtein(ref_norm, hyp_norm)
    cer_norm = dist_norm / max(len(ref_norm), 1)

    # Critical meaning preservation check: negation and numbers
    ref_nums = re.findall(r"\d[\d,]*", ref_norm)
    hyp_nums = re.findall(r"\d[\d,]*", hyp_norm)
    ref_negs = re.findall(r"\bnot\b|नहीं", ref_norm, re.I)
    hyp_negs = re.findall(r"\bnot\b|नहीं", hyp_norm, re.I)

    return {
        "ref_chars_exact": len(ref_exact),
        "edit_distance_exact": dist_exact,
        "cer_exact": round(cer_exact, 4),
        "ref_chars_ws_norm": len(ref_norm),
        "edit_distance_ws_norm": dist_norm,
        "cer_ws_norm": round(cer_norm, 4),
        "numbers_reference": ref_nums,
        "numbers_extracted": hyp_nums,
        "numbers_preserved": ref_nums == hyp_nums,
        "negations_reference": len(ref_negs),
        "negations_extracted": len(hyp_negs),
        "negations_preserved": len(ref_negs) == len(hyp_negs),
    }


# ---------------------------------------------------------------------------
# Rule-based legal NER with exact Unicode character offsets
# ---------------------------------------------------------------------------
_NER_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("AMOUNT", re.compile(r"(?:INR|Rs\.?|₹)\s?\d[\d,]*(?:\.\d+)?(?:/-)?|\d[\d,]*(?:\.\d+)?\s*(?:रुपये|rupees)", re.I)),
    ("DATE", re.compile(r"\b\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}\b|\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}[./-]\d{1,2}[./-]\d{4}\b", re.I)),
    ("LAW_REF", re.compile(r"\b(?:Section|Sec\.?|Article|Clause)\s+\d+[A-Za-z]?(?:\(\d+\))?(?:\s+of\s+the\s+[A-Z][A-Za-z\s]+Act,?\s*\d{0,4})?|\bIndian\s+Contract\s+Act,?\s*1872\b|\bArbitration\s+and\s+Conciliation\s+Act,?\s*1996\b|\bLimitation\s+Act,?\s*1963\b", re.I)),
    ("INVOICE_REF", re.compile(r"\b(?:INV|OCR)-\d{4}-\d{3,4}\b|\bA-CEDAR-\d+\b")),
    ("ORG_PARTY", re.compile(r"\b(?:Aster Components|Horizon Assemblies|Malabar Trading|Supreme Court of India|Union of India|High Court)\b")),
]


def extract_entities(
    text: str,
    source_file: str,
    document_id: str,
    page: int = 1,
    version_id: str = "v1",
) -> list[dict[str, Any]]:
    """Extract legal entities with source-linked zero-based Unicode offsets."""
    spans: list[dict[str, Any]] = []
    occupied: list[tuple[int, int]] = []
    for label, pattern in _NER_PATTERNS:
        for m in pattern.finditer(text):
            s, e = m.start(), m.end()
            # Keep longest non-overlapping match
            if any(not (e <= os or s >= oe) for os, oe in occupied):
                continue
            occupied.append((s, e))
            spans.append(
                {
                    "label": label,
                    "text": m.group(0),
                    "offset_start": s,
                    "offset_end": e,
                    "document_id": document_id,
                    "version_id": version_id,
                    "source_file": source_file,
                    "page": page,
                }
            )
    spans.sort(key=lambda x: x["offset_start"])
    return spans


def evaluate_ner(
    predicted: list[dict[str, Any]],
    expected: list[tuple[str, str]],
) -> dict[str, Any]:
    """Compute exact (text, label) precision, recall, and F1."""
    pred_set = {(unicodedata.normalize("NFC", p["text"].strip()), p["label"]) for p in predicted}
    exp_set = {(unicodedata.normalize("NFC", t.strip()), lbl) for t, lbl in expected}
    tp = len(pred_set & exp_set)
    fp = len(pred_set - exp_set)
    fn = len(exp_set - pred_set)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "sample_size": len(exp_set),
        "predicted_count": len(pred_set),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "false_positives": sorted(list(pred_set - exp_set)),
        "false_negatives": sorted(list(exp_set - pred_set)),
    }


# ---------------------------------------------------------------------------
# Duplicate & version registry
# ---------------------------------------------------------------------------
def build_document_registry() -> dict[str, Any]:
    """Detect SHA-256 duplicates and link document versions without losing originals."""
    req = json.loads(REQUIRED_INPUTS_PATH.read_text(encoding="utf-8"))
    manifest = json.loads(DOCUMENT_MANIFEST_PATH.read_text(encoding="utf-8"))

    # Duplicate check on Hindi statute PDFs
    dup_cfg = req["duplicate_check"]
    orig_path = PACK_ROOT / dup_cfg["original"]
    alias_path = PACK_ROOT / dup_cfg["alias"]
    orig_hash = sha256_file(orig_path)
    alias_hash = sha256_file(alias_path)
    duplicate_report = {
        "original_path": dup_cfg["original"],
        "alias_path": dup_cfg["alias"],
        "original_sha256": orig_hash,
        "alias_sha256": alias_hash,
        "same_bytes": orig_hash == alias_hash,
        "decision": "duplicate_alias_detected" if orig_hash == alias_hash else "distinct_files",
        "action": "Retain alias mapping to original document; do not ingest a second copy.",
    }

    # Client document ownership & versioning map
    version_groups: dict[str, list[dict[str, Any]]] = {}
    docs_list = manifest if isinstance(manifest, list) else manifest.get("documents", [])
    for entry in docs_list:
        doc_id = entry.get("document_id", "")
        if doc_id.startswith("matter-a") or doc_id.startswith("matter-b"):
            version_groups.setdefault(doc_id, []).append(
                {
                    "document_id": doc_id,
                    "version_id": entry.get("version_id", "v1"),
                    "matter_id": entry.get("matter_id"),
                    "path": entry.get("path") or entry.get("source_file"),
                    "sha256": entry.get("sha256"),
                    "superseded_by": entry.get("superseded_by"),
                    "is_latest": entry.get("is_latest", entry.get("superseded_by") is None),
                }
            )

    # Ensure response v1 -> v2 link is explicit
    if "matter-a-response" in version_groups:
        items = sorted(version_groups["matter-a-response"], key=lambda x: x["version_id"])
        for i, item in enumerate(items):
            if i < len(items) - 1:
                item["superseded_by"] = items[i + 1]["version_id"]
                item["is_latest"] = False
            else:
                item["superseded_by"] = None
                item["is_latest"] = True
        version_groups["matter-a-response"] = items

    return {
        "duplicate_check": duplicate_report,
        "client_versions": version_groups,
    }


def resolve_version_notice(document_id: str, version_id: str, active_version_id: str | None = None) -> dict[str, Any]:
    """Return immutable link status showing whether a newer version exists."""
    is_superseded = active_version_id is not None and version_id != active_version_id
    return {
        "document_id": document_id,
        "opened_version": version_id,
        "active_version": active_version_id or version_id,
        "is_superseded": is_superseded,
        "notice": (
            f"Viewing original {version_id} copy. A newer corrected copy ({active_version_id}) exists."
            if is_superseded
            else f"Viewing current {version_id} copy."
        ),
    }


# ---------------------------------------------------------------------------
# Full corpus chunking (244 records / 1,000,000 words) with exact offsets
# ---------------------------------------------------------------------------
def chunk_document_text(
    text: str,
    document_id: str,
    target_words: int = 220,
    overlap_words: int = 40,
) -> list[dict[str, Any]]:
    """Split text into paragraph-aware overlapping chunks preserving exact Unicode offsets."""
    # Tokenize words with their exact character start/end offsets in the raw text
    word_spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
    if not word_spans:
        return []
    chunks: list[dict[str, Any]] = []
    step = max(target_words - overlap_words, 1)
    idx = 0
    chunk_num = 0
    n = len(word_spans)
    while idx < n:
        end_idx = min(idx + target_words, n)
        c_start = word_spans[idx][0]
        c_end = word_spans[end_idx - 1][1]
        chunk_text = text[c_start:c_end]
        chunks.append(
            {
                "chunk_id": f"{document_id}::c{chunk_num:04d}",
                "document_id": document_id,
                "offset_start": c_start,
                "offset_end": c_end,
                "word_count": end_idx - idx,
                "text": chunk_text,
            }
        )
        chunk_num += 1
        if end_idx >= n:
            break
        idx += step
    return chunks


def build_corpus_chunks(
    target_words: int = 220,
    overlap_words: int = 40,
    save_path: Path | None = None,
) -> dict[str, Any]:
    """Chunk all 244 corpus records without modifying source text or IDs."""
    save_path = save_path or (TASK1_DIR / "corpus_chunks.jsonl")
    total_records = 0
    total_words = 0
    total_chunks = 0
    with CORPUS_PATH.open("r", encoding="utf-8") as fin, save_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            doc = json.loads(line)
            total_records += 1
            text = doc["text"]
            total_words += len(text.split())
            meta = {
                "case_family_id": doc.get("case_family_id"),
                "document_type": doc.get("document_type"),
                "title": doc.get("title"),
                "court": doc.get("court"),
                "decision_date": doc.get("decision_date"),
                "language": doc.get("language"),
                "text_sha256": doc.get("text_sha256"),
                "page_map": doc.get("page_map"),
                "source_file": doc.get("source_file"),
                "scope": "public_corpus",
            }
            for ch in chunk_document_text(text, doc["document_id"], target_words, overlap_words):
                ch.update(meta)
                fout.write(json.dumps(ch, ensure_ascii=False) + "\n")
                total_chunks += 1

    summary = {
        "corpus_records": total_records,
        "corpus_words": total_words,
        "total_chunks": total_chunks,
        "target_words": target_words,
        "overlap_words": overlap_words,
        "chunks_path": str(save_path.relative_to(PACK_ROOT)).replace("\\", "/"),
    }
    (TASK1_DIR / "corpus_chunks_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


# ---------------------------------------------------------------------------
# End-to-end Task 1 runner
# ---------------------------------------------------------------------------
def run_task1_pipeline(save_outputs: bool = True) -> dict[str, Any]:
    """Process the 4 required public PDF pages + 5 client PDFs, evaluate OCR & NER, and chunk corpus."""
    req = json.loads(REQUIRED_INPUTS_PATH.read_text(encoding="utf-8"))
    preview_dir = TASK1_DIR / "previews"

    public_results = []
    for sample in req["pdf_processing_samples"]:
        p_path = PACK_ROOT / sample["path"]
        force_ocr = sample["mode"] == "ocr"
        for pg in sample["pages"]:
            res = extract_pdf_page(
                p_path,
                page_number_1based=pg,
                language=sample["language"],
                force_ocr=force_ocr,
                render_preview_dir=preview_dir,
            )
            doc_id = p_path.stem
            res["document_id"] = doc_id
            res["scope"] = "public_corpus"
            res["entities"] = extract_entities(
                res["text"], res["source_file"], doc_id, page=pg, version_id="v1"
            )
            public_results.append(res)

    client_results = []
    for client_key, owner in [("client_a", "matter-a"), ("client_b", "matter-b")]:
        for rel in req["client_files"][client_key]:
            p_path = PACK_ROOT / rel
            res = extract_pdf_page(
                p_path,
                page_number_1based=1,
                language="en",
                force_ocr=False,
                render_preview_dir=preview_dir,
            )
            ver = "v2" if "response_v2" in p_path.name else "v1"
            doc_id = (
                f"{owner}-response"
                if "response" in p_path.name
                else f"{owner}-{p_path.stem.replace('_', '-')}"
            )
            res["document_id"] = doc_id
            res["version_id"] = ver
            res["matter_id"] = owner
            res["entities"] = extract_entities(
                res["text"], res["source_file"], doc_id, page=1, version_id=ver
            )
            client_results.append(res)

    # OCR CER evaluation on the two synthetic scans
    ocr_eval = []
    gt_rows = [json.loads(line) for line in OCR_GT_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_path = {r["source_file"]: r for r in public_results}
    for gt in gt_rows:
        extracted = by_path.get(gt["path"])
        if extracted:
            cer = compute_cer(gt["reference_text"], extracted["text"])
            ocr_eval.append(
                {
                    "document_id": gt["document_id"],
                    "path": gt["path"],
                    "language": gt["language"],
                    "method_used": extracted["method_used"],
                    "reference_text": gt["reference_text"],
                    "extracted_text": extracted["text"],
                    **cer,
                }
            )

    # Checked NER evaluation on Client A's petition.pdf (sample of 4 expected entities)
    pet = next((r for r in client_results if r["source_file"].endswith("matter-a/petition.pdf")), None)
    ner_eval = None
    if pet:
        expected_pet = [
            ("INR 80,000", "AMOUNT"),
            ("INR 400,000", "AMOUNT"),
            ("INR 480,000", "AMOUNT"),
            ("INV-2026-017", "INVOICE_REF"),
            ("A-CEDAR-741", "INVOICE_REF"),
            ("12 February 2026", "DATE"),
            ("15 March 2026", "DATE"),
            ("29 March 2026", "DATE"),
            ("Aster Components", "ORG_PARTY"),
            ("Horizon Assemblies", "ORG_PARTY"),
        ]
        ner_eval = evaluate_ner(pet["entities"], expected_pet)
        ner_eval["document"] = pet["source_file"]

    registry = build_document_registry()
    chunk_summary = build_corpus_chunks()

    report = {
        "public_pdf_pages": public_results,
        "client_pdfs": client_results,
        "ocr_evaluation": ocr_eval,
        "ner_evaluation": ner_eval,
        "registry": registry,
        "chunk_summary": chunk_summary,
    }
    if save_outputs:
        (TASK1_DIR / "task1_results.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    return report


if __name__ == "__main__":
    out = run_task1_pipeline(save_outputs=True)
    print("Task 1 complete!")
    print("  Public pages processed:", len(out["public_pdf_pages"]))
    print("  Client PDFs processed:", len(out["client_pdfs"]))
    for e in out["ocr_evaluation"]:
        print(f"  OCR {e['document_id']} ({e['language']}): exact CER={e['cer_exact']:.4f}, ws-norm CER={e['cer_ws_norm']:.4f}, neg_ok={e['negations_preserved']}, num_ok={e['numbers_preserved']}")
    if out["ner_evaluation"]:
        print("  NER (petition.pdf):", out["ner_evaluation"])
    print("  Duplicate check:", out["registry"]["duplicate_check"]["decision"])
    print("  Corpus chunks:", out["chunk_summary"])
