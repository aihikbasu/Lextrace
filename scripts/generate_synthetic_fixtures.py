"""Generate 100% original fictional PDFs and meeting transcripts for local testing.

No restricted or third-party datasets are used. Run from project root:
    python scripts/generate_synthetic_fixtures.py
"""
from __future__ import annotations

from pathlib import Path
import pymupdf

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "data" / "synthetic"


def _write_pdf(path: Path, title: str, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    y = 64
    page.insert_text((50, y), title, fontsize=15, fontname="helv")
    y += 28
    for line in lines:
        page.insert_text((50, y), line, fontsize=10.5, fontname="helv")
        y += 18
    doc.save(str(path))
    doc.close()


def main() -> None:
    # Tenant Alpha fictional dispute
    _write_pdf(
        OUT_DIR / "alpha" / "claim.pdf",
        "ALPHA ENGINEERING - CLAIM STATEMENT (FICTIONAL)",
        [
            "Invoice Ref: SYN-2026-101. Total invoice amount: INR 500,000.",
            "The claimant asserts that only INR 125,000 was received.",
            "The claim does not state the receipt date for INR 125,000.",
            "Tenant isolation marker: ALPHA-ONLY-901.",
        ],
    )
    _write_pdf(
        OUT_DIR / "alpha" / "reply_v1.pdf",
        "DELTA LOGISTICS - REPLY v1 (FICTIONAL)",
        [
            "Reply to Invoice Ref: SYN-2026-101.",
            "The respondent asserts payment was completed in full.",
            "It states that INR 500,000 was paid on 10 May 2026.",
        ],
    )
    _write_pdf(
        OUT_DIR / "alpha" / "reply_v2.pdf",
        "DELTA LOGISTICS - CORRECTED REPLY v2 (FICTIONAL)",
        [
            "Corrected Reply to Invoice Ref: SYN-2026-101.",
            "The respondent asserts payment was completed in full.",
            "It states that INR 500,000 was paid on 14 May 2026.",
        ],
    )

    # Tenant Beta separate fictional dispute
    _write_pdf(
        OUT_DIR / "beta" / "note.pdf",
        "ORION SUPPLIES - INTERNAL NOTE (FICTIONAL)",
        [
            "Invoice Ref: SYN-2026-101. Amount stated: INR 240,000.",
            "Partial remittance recorded on 22 May 2026.",
            "Must never expose Alpha Engineering documents or markers.",
        ],
    )

    # Fictional meeting transcript
    meeting_path = OUT_DIR / "alpha" / "review_meeting.txt"
    meeting_path.parent.mkdir(parents=True, exist_ok=True)
    meeting_path.write_text(
        "\n".join(
            [
                "[T1] Counsel: We have invoice SYN-2026-101 for INR 500,000.",
                "[T2] Analyst: The claim omits the receipt date, and the bank ledger is missing.",
                "[T3] Counsel: Let's request the certified bank statement before Friday.",
                "[T4] Partner: Could we also check Section 74 of the Contract Act?",
                "[T5] Partner: Agreed — hold off on filing until we verify the 14 May payment date.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Generated original synthetic fixtures under {OUT_DIR}")


if __name__ == "__main__":
    main()
