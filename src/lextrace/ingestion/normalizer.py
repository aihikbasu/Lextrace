"""Novelty #1: Devanagari glyph-order corruption detector, reversible normalizer & safety diff.

Motivations observed on real Indian statutory PDFs and OCR scans:
1. Legacy font cmaps in native Hindi PDFs silently corrupt Devanagari glyphs
   (e.g., turning 'नहीं' into 'िहीं', inserting spurious spaces inside conjuncts).
2. OCR engines often emit Devanagari numerals ('४,८०,०००') and ASCII pipes ('|')
   instead of ASCII digits ('4,80,000') and danda ('।'), inflating CER even when
   the semantic value is preserved.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any

# Bidirectional Devanagari <-> ASCII digit tables
_DEVA_DIGITS = "०१२३४५६७८९"
_ASCII_DIGITS = "0123456789"
_DEVA_TO_ASCII = str.maketrans(_DEVA_DIGITS, _ASCII_DIGITS)
_ASCII_TO_DEVA = str.maketrans(_ASCII_DIGITS, _DEVA_DIGITS)

# Known glyph-substitution signatures seen in broken legacy Hindi PDF cmaps
_BROKEN_HI_SIGNATURES = (
    "िहीं",  # corrupted 'नहीं' (not)
    "िह",    # word-initial short-i matra without preceding consonant
    "िून्",  # corrupted 'शून्य' (void)
    "विवित", # corrupted 'विदित' (known/law)
)

# Common valid Hindi negation tokens
_NEGATION_RE = re.compile(
    r"\b(?:not|no|never|neither|nor|denies|denied|disputes|without)\b|नहीं|नही|मत",
    re.IGNORECASE,
)
_NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")


@dataclass(frozen=True)
class TextHealthReport:
    is_corrupted: bool
    reason: str
    deva_ratio: float
    suspicious_matra_count: int
    broken_signature_hits: list[str]


def detect_pdf_text_corruption(text: str, language: str = "en") -> TextHealthReport:
    """Detect empty, replacement-char, CID-token, or Devanagari glyph-order corruption."""
    stripped = text.strip()
    if len(stripped) < 15:
        return TextHealthReport(True, "empty_or_too_short", 0.0, 0, [])
    if "\ufffd" in stripped:
        return TextHealthReport(True, "contains_replacement_char", 0.0, 0, [])
    if "(cid:" in stripped:
        return TextHealthReport(True, "contains_cid_glyph_tokens", 0.0, 0, [])

    control_chars = sum(1 for ch in stripped if ord(ch) < 32 and ch not in "\n\r\t")
    if control_chars / max(len(stripped), 1) > 0.02:
        return TextHealthReport(True, "excessive_control_chars", 0.0, 0, [])

    deva_chars = sum(1 for ch in stripped if "\u0900" <= ch <= "\u097f")
    deva_ratio = deva_chars / max(len(stripped), 1)

    if language == "hi":
        if deva_ratio < 0.15:
            return TextHealthReport(True, "missing_devanagari_unicode", round(deva_ratio, 4), 0, [])
        # A leading short-i matra (\u093f) at start of a word or after whitespace is illegal in Unicode order
        suspicious_matras = len(re.findall(r"(?:^|\s)\u093f", stripped))
        sig_hits = [sig for sig in _BROKEN_HI_SIGNATURES if sig in stripped]
        if suspicious_matras >= 2 or sig_hits:
            return TextHealthReport(
                True,
                "devanagari_glyph_order_corruption",
                round(deva_ratio, 4),
                suspicious_matras,
                sig_hits,
            )

    return TextHealthReport(False, "ok", round(deva_ratio, 4), 0, [])


def normalize_legal_text(
    text: str,
    *,
    deva_digits_to_ascii: bool = True,
    pipe_to_danda: bool = True,
    fix_digit_letter_o: bool = True,
    collapse_whitespace: bool = True,
) -> str:
    """Apply canonical, reversible normalization while preserving semantic characters."""
    out = unicodedata.normalize("NFC", text)
    if deva_digits_to_ascii:
        out = out.translate(_DEVA_TO_ASCII)
    if fix_digit_letter_o:
        # Repair OCR letter 'O'/'o' sandwiched between digits (e.g., '2O26' -> '2026')
        out = re.sub(r"(?<=\d)[Oo](?=\d)", "0", out)
    has_deva = bool(re.search(r"[\u0900-\u097f]", out))
    if pipe_to_danda and has_deva:
        # Replace OCR pipe or stray capital 'I' directly after Hindi words or digits with Devanagari danda
        out = re.sub(r"(?<=[\u0900-\u097f0-9])\s*\|", "।", out)
        out = re.sub(r"(?<=[\u0900-\u097f])I(?=\s|$)", "।", out)
    if collapse_whitespace:
        out = re.sub(r"\s+", " ", out).strip()
    return out


def check_meaning_preservation(reference: str, extracted: str) -> dict[str, Any]:
    """Compare critical numbers and negation tokens between reference and extracted text."""
    ref_norm = normalize_legal_text(reference)
    ext_norm = normalize_legal_text(extracted)

    ref_nums = _NUMBER_RE.findall(ref_norm)
    ext_nums = _NUMBER_RE.findall(ext_norm)
    ref_negs = _NEGATION_RE.findall(ref_norm)
    ext_negs = _NEGATION_RE.findall(ext_norm)

    return {
        "numbers_reference": ref_nums,
        "numbers_extracted": ext_nums,
        "numbers_preserved": ref_nums == ext_nums,
        "negation_count_reference": len(ref_negs),
        "negation_count_extracted": len(ext_negs),
        "negations_preserved": len(ref_negs) == len(ext_negs),
        "alarm": not (ref_nums == ext_nums and len(ref_negs) == len(ext_negs)),
    }
