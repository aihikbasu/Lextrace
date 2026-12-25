"""Master reproducible pipeline runner for all 5 Vaidh tasks."""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vaidh.task1_ingest import run_task1_pipeline
from vaidh.task2_search import build_indexes, run_task2_evaluation
from vaidh.task3_reranker import run_task3_pipeline
from vaidh.task4_evidence import (
    compare_client_a_accounts,
    evaluate_all_claim_checks,
)
from vaidh.task4_meetings import run_task4_meeting_pipeline
from vaidh.task5_dependability import run_task5_pipeline
from vaidh.config import TASK4_DIR
import json


def main() -> None:
    t0 = time.time()
    print("=== [1/5] Running Task 1: PDF extraction, OCR, CER, NER, dedup, chunking ===")
    run_task1_pipeline(save_outputs=True)

    print("\n=== [2/5] Running Task 2: Full-corpus BM25 + Dense + Hybrid + Mini GraphRAG ===")
    build_indexes()
    run_task2_evaluation()

    print("\n=== [3/5] Running Task 3: Curated pairs (>=60), reranker ablation & public eval ===")
    run_task3_pipeline()

    print("\n=== [4/5] Running Task 4: Dynamic comparison, claims C01-C09 & DistilBERT meeting classifier ===")
    cmp_v1 = compare_client_a_accounts("v1")
    cmp_v2 = compare_client_a_accounts("v2")
    (TASK4_DIR / "comparison_v1.json").write_text(json.dumps(cmp_v1, ensure_ascii=False, indent=2), encoding="utf-8")
    (TASK4_DIR / "comparison_v2.json").write_text(json.dumps(cmp_v2, ensure_ascii=False, indent=2), encoding="utf-8")
    evaluate_all_claim_checks()
    run_task4_meeting_pipeline(epochs=4, batch_size=32, lr=4e-5, seed=42)

    print("\n=== [5/5] Running Task 5: Isolation, revision, latency/RAM benchmark & failure sims ===")
    run_task5_pipeline()

    print(f"\nALL 5 TASKS COMPLETE in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
