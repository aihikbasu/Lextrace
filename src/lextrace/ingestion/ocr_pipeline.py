"""PDF extraction pipeline with automatic Devanagari corruption-triggered OCR fallback."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pymupdf

from lextrace.ingestion.normalizer import detect_pdf_text_corruption, normalize_legal_text
from lextrace.isolation import LexTraceError


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_page(
    pdf_path: Path,
    page_number_1based: int = 1,
    language: str = "en",
    force_ocr: bool = False,
    ocr_dpi: int = 250,
) -> dict[str, Any]:
    """Extract a 1-based PDF page; auto-routes corrupted native Hindi/English text to EasyOCR."""
    if not pdf_path.exists():
        raise LexTraceError("pdf_extraction", f"PDF not found: {pdf_path}")
    try:
        doc = pymupdf.open(str(pdf_path))
    except Exception as exc:
        raise LexTraceError("pdf_extraction", f"Failed to open {pdf_path.name}: {exc}") from exc

    if page_number_1based < 1 or page_number_1based > len(doc):
        doc.close()
        raise LexTraceError(
            "pdf_extraction",
            f"Page {page_number_1based} out of range (1..{len(doc)}) for {pdf_path.name}",
        )

    page = doc[page_number_1based - 1]
    native_text = page.get_text("text") or ""
    health = detect_pdf_text_corruption(native_text, language=language)

    method_used = "native_pymupdf"
    raw_text = native_text

    if force_ocr or health.is_corrupted:
        try:
            import easyocr  # Optional ML dependency

            langs = ["hi", "en"] if language == "hi" else ["en"]
            reader = easyocr.Reader(langs, gpu=False, verbose=False)
            img_bytes = page.get_pixmap(dpi=ocr_dpi).tobytes("png")
            results = reader.readtext(img_bytes, detail=1, paragraph=True)
            results_sorted = sorted(
                results,
                key=lambda item: (min(pt[1] for pt in item[0]), min(pt[0] for pt in item[0])),
            )
            ocr_text = "\n".join(item[1].strip() for item in results_sorted if item[1].strip())
            if ocr_text.strip():
                raw_text = ocr_text
                method_used = f"ocr_easyocr_{language}"
        except ImportError as exc:
            doc.close()
            raise LexTraceError(
                "ocr_fallback",
                "Corrupted/scanned PDF requires EasyOCR. Install with: pip install -e '.[ml]'",
            ) from exc

    doc.close()
    return {
        "file": str(pdf_path),
        "page": page_number_1based,
        "language": language,
        "sha256": sha256_file(pdf_path),
        "method_used": method_used,
        "native_health": health.__dict__,
        "raw_text": raw_text,
        "normalized_text": normalize_legal_text(raw_text),
    }
