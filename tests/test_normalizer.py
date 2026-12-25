"""Unit tests for Devanagari corruption detection, normalization, and meaning safety."""
from lextrace.ingestion.normalizer import (
    check_meaning_preservation,
    detect_pdf_text_corruption,
    normalize_legal_text,
)


def test_clean_english_text_passes():
    sample = "The invoice has NOT been fully paid. Amount received: INR 80,000."
    report = detect_pdf_text_corruption(sample, language="en")
    assert not report.is_corrupted
    assert report.reason == "ok"


def test_corrupted_hindi_native_pdf_detected():
    corrupted = "कोई भी प्रस्थापना प्रवतसंहृत की जा सकेगी, ककन्तु उसके पश्चात िहीं । यह िून् य करार है।"
    report = detect_pdf_text_corruption(corrupted, language="hi")
    assert report.is_corrupted
    assert report.reason == "devanagari_glyph_order_corruption"
    assert "िहीं" in report.broken_signature_hits


def test_reversible_deva_digit_and_danda_normalization():
    ocr_raw = "कुल चालान राशि: ४,८०,००० रुपये| भुगतान नहीं हुआ है|"
    normalized = normalize_legal_text(ocr_raw)
    assert "4,80,000" in normalized
    assert "रुपये।" in normalized
    assert "है।" in normalized


def test_meaning_preservation_detects_missing_negation():
    ref = "The invoice has NOT been fully paid. Total: INR 480,000."
    bad = "The invoice has been fully paid. Total: INR 480,000."
    res = check_meaning_preservation(ref, bad)
    assert res["numbers_preserved"] is True
    assert res["negations_preserved"] is False
    assert res["alarm"] is True


def test_meaning_preservation_matches_deva_digits_after_norm():
    ref = "कुल राशि: 4,80,000 रुपये। भुगतान नहीं हुआ है।"
    ocr = "कुल राशि: ४,८०,००० रुपये| भुगतान नहीं हुआ है|"
    res = check_meaning_preservation(ref, ocr)
    assert res["numbers_preserved"] is True
    assert res["negations_preserved"] is True
    assert res["alarm"] is False


def test_digit_letter_o_and_hindi_trailing_i_repair():
    ocr = "यह पृष्ठ हैI चालान संख्या OCR 2O26-004| राशि ४,८०,००० रुपये|"
    out = normalize_legal_text(ocr)
    assert "है।" in out
    assert "2026-004।" in out
    assert "4,80,000 रुपये।" in out
