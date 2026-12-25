"""Central path and constant configuration for Vaidh."""
from pathlib import Path

PACK_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PACK_ROOT / "data"
ARTIFACTS_DIR = PACK_ROOT / "artifacts"

# Source data paths (relative to PACK_ROOT as required)
CORPUS_PATH = DATA_DIR / "clean_corpus" / "documents.jsonl"
SPLITS_PATH = DATA_DIR / "clean_corpus" / "splits.jsonl"
REQUIRED_INPUTS_PATH = DATA_DIR / "required_inputs.json"
DOCUMENT_MANIFEST_PATH = DATA_DIR / "document_manifest.json"
SCENARIO_CHECKS_PATH = DATA_DIR / "scenario_checks.json"

RETRIEVAL_QUERIES_PATH = DATA_DIR / "evaluation" / "retrieval_queries.jsonl"
RETRIEVAL_REFS_PATH = DATA_DIR / "evaluation" / "retrieval_reference_passages.jsonl"

OCR_GT_PATH = DATA_DIR / "references" / "ocr_ground_truth.jsonl"
REVIEW_EXAMPLE_PATH = DATA_DIR / "references" / "review_example.json"
CLAIM_CHECKS_PATH = DATA_DIR / "references" / "claim_checks.jsonl"

MEETINGS_DIR = DATA_DIR / "meetings"
MEETING_TRAIN_PATH = MEETINGS_DIR / "train.jsonl"
MEETING_DEV_PATH = MEETINGS_DIR / "dev.jsonl"
MEETING_EVAL_PATH = MEETINGS_DIR / "public_eval.jsonl"
MEETING_MANIFEST_PATH = MEETINGS_DIR / "meeting_manifest.jsonl"
LABEL_SCHEMA_PATH = MEETINGS_DIR / "label_schema.json"
CLIENT_A_MEETING_PATH = MEETINGS_DIR / "client_a_meeting.txt"

MATTERS_DIR = DATA_DIR / "matters"

# Generated artifact paths
TASK1_DIR = ARTIFACTS_DIR / "task1"
TASK2_DIR = ARTIFACTS_DIR / "task2"
TASK3_DIR = ARTIFACTS_DIR / "task3"
TASK4_DIR = ARTIFACTS_DIR / "task4"
TASK5_DIR = ARTIFACTS_DIR / "task5"
CACHE_DIR = ARTIFACTS_DIR / "cache"

for _d in [TASK1_DIR, TASK2_DIR, TASK3_DIR, TASK4_DIR, TASK5_DIR, CACHE_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

# Model defaults
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MEETING_MODEL_NAME = "distilbert-base-uncased"

# Allowed client matters
MATTER_IDS = ("matter-a", "matter-b")
PUBLIC_SCOPE = "public_corpus"
