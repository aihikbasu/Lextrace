"""Devanagari-aware PDF/OCR integrity detection, normalization, and safety checks."""

from lextrace.ingestion.normalizer import (
    TextHealthReport,
    check_meaning_preservation,
    detect_pdf_text_corruption,
    normalize_legal_text,
)

__all__ = [
    "TextHealthReport",
    "check_meaning_preservation",
    "detect_pdf_text_corruption",
    "normalize_legal_text",
]
