"""Task 4 Part 2: Contextual 12-role legal meeting classifier (DistilBERT) & Client A minutes."""
from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset

from vaidh.config import (
    LABEL_SCHEMA_PATH,
    MEETING_DEV_PATH,
    MEETING_EVAL_PATH,
    MEETING_MODEL_NAME,
    MEETING_TRAIN_PATH,
    PACK_ROOT,
    TASK4_DIR,
)

CONTEXT_BEFORE_CHARS = 90
CONTEXT_AFTER_CHARS = 60
MAX_SEQ_LEN = 112


def load_label_schema() -> tuple[list[str], dict[str, int], dict[int, str]]:
    schema = json.loads(LABEL_SCHEMA_PATH.read_text(encoding="utf-8"))
    labels_sorted = sorted(schema["labels"], key=lambda x: x["id"])
    names = [x["name"] for x in labels_sorted]
    name_to_id = {x["name"]: x["id"] for x in labels_sorted}
    id_to_name = {x["id"]: x["name"] for x in labels_sorted}
    return names, name_to_id, id_to_name


def build_context_text(transcript: str, offset_start: int, offset_end: int, span_text: str) -> str:
    """Build identical surrounding-context input for both initial baseline and fine-tuned model."""
    prev_ctx = transcript[max(0, offset_start - CONTEXT_BEFORE_CHARS) : offset_start].strip()
    next_ctx = transcript[offset_end : min(len(transcript), offset_end + CONTEXT_AFTER_CHARS)].strip()
    # Clean excessive whitespace inside context windows while keeping target exact
    prev_ctx = re.sub(r"\s+", " ", prev_ctx)
    next_ctx = re.sub(r"\s+", " ", next_ctx)
    target = re.sub(r"\s+", " ", span_text).strip()
    return f"Previous context: {prev_ctx} | Target span: {target} | Next context: {next_ctx}"


def load_meeting_split(jsonl_path: Path, name_to_id: dict[str, int]) -> list[dict[str, Any]]:
    """Load annotation rows and fetch full transcript from source_file relative to PACK_ROOT."""
    items: list[dict[str, Any]] = []
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        transcript_path = PACK_ROOT / row["source_file"]
        transcript = transcript_path.read_text(encoding="utf-8")
        for sp in row["spans"]:
            s = int(sp["offset_start"])
            e = int(sp["offset_end"])
            text = sp["text"]
            items.append(
                {
                    "meeting_id": row["meeting_id"],
                    "source_file": row["source_file"],
                    "span_id": sp["span_id"],
                    "turn_id": sp.get("turn_id"),
                    "speaker": sp.get("speaker"),
                    "offset_start": s,
                    "offset_end": e,
                    "text": text,
                    "context_input": build_context_text(transcript, s, e, text),
                    "label_name": sp["label"],
                    "label_id": name_to_id[sp["label"]],
                }
            )
    return items


class SpanDataset(Dataset):
    def __init__(self, encodings: dict[str, torch.Tensor], labels: list[int]) -> None:
        self.encodings = encodings
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


def compute_macro_and_per_class_metrics(
    y_true: list[int],
    y_pred: list[int],
    label_names: list[str],
) -> dict[str, Any]:
    """Pool evaluation spans and compute per-class P/R/F1 + exact 12-class macro-F1 (0 if undefined)."""
    num_labels = len(label_names)
    p, r, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(range(num_labels)),
        zero_division=0,
    )
    per_class = []
    for i, name in enumerate(label_names):
        per_class.append(
            {
                "id": i,
                "label": name,
                "precision": round(float(p[i]), 4),
                "recall": round(float(r[i]), 4),
                "f1": round(float(f1[i]), 4),
                "support": int(support[i]),
            }
        )
    macro_f1 = float(np.mean(f1))
    accuracy = float(np.mean(np.array(y_true) == np.array(y_pred)))
    return {
        "macro_f1": round(macro_f1, 4),
        "accuracy": round(accuracy, 4),
        "total_spans": len(y_true),
        "per_class": per_class,
    }


def predict_loader(model, loader: DataLoader, device: torch.device) -> tuple[list[int], list[float]]:
    model.eval()
    preds: list[int] = []
    confs: list[float] = []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            probs = torch.softmax(logits, dim=-1)
            conf, pred = torch.max(probs, dim=-1)
            preds.extend(pred.cpu().tolist())
            confs.extend(conf.cpu().tolist())
    return preds, confs


# ---------------------------------------------------------------------------
# Generate structured Client A minutes from predicted roles
# ---------------------------------------------------------------------------
_PERSON_RE = re.compile(r"\b(Meera|Arjun|Priya|Rohan|Vikram|Anita|Karan|Neha|Advocate\s+[A-Z][a-z]+|Counsel)\b")
_DATE_RE = re.compile(
    r"\b(\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)(?:\s+\d{4})?"
    r"|Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday|tomorrow|next\s+\w+|by\s+\w+\s+\d{1,2})\b",
    re.I,
)
_CANCEL_RE = re.compile(r"\b(?:cancel|cancelled|withdraw|withdrawn|hold\s+off|don't\s+send|do\s+not\s+send|ignore|superseded|instead|revised|postpone)\b", re.I)


def generate_minutes_from_predictions(
    client_a_rows: list[dict[str, Any]],
    pred_ids: list[int],
    pred_confs: list[float],
    id_to_name: dict[int, str],
) -> dict[str, Any]:
    """Convert predicted semantic role spans into grounded, source-linked meeting minutes."""
    annotated = []
    for row, pid, conf in zip(client_a_rows, pred_ids, pred_confs):
        role = id_to_name[pid]
        annotated.append(
            {
                "span_id": row["span_id"],
                "turn_id": row["turn_id"],
                "speaker": row["speaker"],
                "offset_start": row["offset_start"],
                "offset_end": row["offset_end"],
                "text": row["text"],
                "predicted_role": role,
                "confidence": round(float(conf), 4),
                "gold_role_for_audit": row["label_name"],
            }
        )

    sections: dict[str, list[dict[str, Any]]] = {
        "relevant_facts": [],
        "legal_references_and_views": [],
        "required_or_missing_documents": [],
        "decisions": [],
        "pending_actions": [],
        "tentative_recommendations": [],
        "open_questions": [],
        "risks": [],
        "scheduled_events_and_deadlines": [],
    }

    # Check later context for revised/cancelled cues
    for idx, item in enumerate(annotated):
        role = item["predicted_role"]
        txt = item["text"]
        # Scan up to 6 subsequent spans for cancellation/revision referencing similar topic
        later_text = " ".join(x["text"] for x in annotated[idx + 1 : idx + 7])
        status_flag = "cancelled_or_revised" if _CANCEL_RE.search(txt) else "active"
        if role in ("DECISION", "ACTION_ITEM") and status_flag == "active":
            if re.search(r"\b(?:cancel|hold\s+off|revised|instead|changed\s+our\s+mind|not\s+now)\b", later_text, re.I):
                # Only mark if shared noun/verb overlap hints it refers to the same point
                item_words = {w.lower() for w in re.findall(r"[a-zA-Z]{5,}", txt)}
                later_words = {w.lower() for w in re.findall(r"[a-zA-Z]{5,}", later_text)}
                if len(item_words & later_words) >= 2:
                    status_flag = "possibly_revised_later_see_subsequent_turns"

        entry = {
            "span_id": item["span_id"],
            "turn_id": item["turn_id"],
            "speaker": item["speaker"],
            "text": txt,
            "offset_start": item["offset_start"],
            "offset_end": item["offset_end"],
            "predicted_role": role,
            "confidence": item["confidence"],
            "status_note": status_flag,
        }

        if role == "FACT":
            sections["relevant_facts"].append(entry)
        elif role in ("LEGAL_REFERENCE", "LEGAL_INTERPRETATION"):
            sections["legal_references_and_views"].append(entry)
        elif role == "DOCUMENT_STATUS":
            sections["required_or_missing_documents"].append(entry)
        elif role == "DECISION":
            sections["decisions"].append(entry)
        elif role == "ACTION_ITEM":
            m_owner = _PERSON_RE.search(txt)
            # Also check speaker only if first-person commitment ("I will / I'll")
            if m_owner:
                assignee = m_owner.group(1)
            elif re.search(r"\b(i'll|i\s+will|let\s+me)\b", txt, re.I) and item["speaker"]:
                assignee = item["speaker"]
            else:
                assignee = "not stated"
            m_dl = _DATE_RE.search(txt)
            deadline = m_dl.group(1) if m_dl else "not stated"
            entry["assignee"] = assignee
            entry["deadline"] = deadline
            sections["pending_actions"].append(entry)
        elif role == "RECOMMENDATION":
            entry["note"] = "Tentative suggestion only — NOT converted into an active action item."
            sections["tentative_recommendations"].append(entry)
        elif role == "OPEN_QUESTION":
            sections["open_questions"].append(entry)
        elif role == "RISK":
            sections["risks"].append(entry)
        elif role in ("SCHEDULED_EVENT", "DEADLINE"):
            sections["scheduled_events_and_deadlines"].append(entry)

    return {
        "meeting_id": "client-a-meeting",
        "source_file": "data/meetings/client_a_meeting.txt",
        "matter_id": "matter-a",
        "privacy_note": "Private Client A evidence (public_eval split does NOT grant Client B access).",
        "total_spans": len(annotated),
        "predicted_spans": annotated,
        "minutes": sections,
    }


# ---------------------------------------------------------------------------
# Train & evaluate initial vs fine-tuned DistilBERT meeting role classifier
# ---------------------------------------------------------------------------
def run_task4_meeting_pipeline(
    epochs: int = 4,
    batch_size: int = 32,
    lr: float = 1e-4,
    seed: int = 42,
) -> dict[str, Any]:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    label_names, name_to_id, id_to_name = load_label_schema()
    train_items = load_meeting_split(MEETING_TRAIN_PATH, name_to_id)
    dev_items = load_meeting_split(MEETING_DEV_PATH, name_to_id)
    eval_items = load_meeting_split(MEETING_EVAL_PATH, name_to_id)
    print(f"Loaded meetings: train={len(train_items)} spans, dev={len(dev_items)} spans, public_eval={len(eval_items)} spans")

    tokenizer = AutoTokenizer.from_pretrained(MEETING_MODEL_NAME)

    def _encode(items: list[dict[str, Any]]) -> SpanDataset:
        enc = tokenizer(
            [x["context_input"] for x in items],
            truncation=True,
            padding=True,
            max_length=MAX_SEQ_LEN,
            return_tensors="pt",
        )
        return SpanDataset(enc, [x["label_id"] for x in items])

    train_ds = _encode(train_items)
    dev_ds = _encode(dev_items)
    eval_ds = _encode(eval_items)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    dev_loader = DataLoader(dev_ds, batch_size=64, shuffle=False)
    eval_loader = DataLoader(eval_ds, batch_size=64, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Instantiate model with 12-label classification head
    model = AutoModelForSequenceClassification.from_pretrained(
        MEETING_MODEL_NAME,
        num_labels=len(label_names),
        id2label=id_to_name,
        label2id=name_to_id,
    ).to(device)

    # 1. Evaluate INITIAL baseline (before any weight updates!)
    print("Evaluating initial (unfinetuned 12-label head) baseline on public_eval...")
    init_preds, init_confs = predict_loader(model, eval_loader, device)
    y_eval_true = [x["label_id"] for x in eval_items]
    init_metrics = compute_macro_and_per_class_metrics(y_eval_true, init_preds, label_names)
    print(f"  Initial baseline macro-F1={init_metrics['macro_f1']:.4f}, acc={init_metrics['accuracy']:.4f}")

    # 2. Fine-tune top-2 transformer layers + classification head (updates pretrained weights, fast on CPU)
    for name, param in model.named_parameters():
        if name.startswith("distilbert.transformer.layer.4") or name.startswith("distilbert.transformer.layer.5") or "classifier" in name:
            param.requires_grad = True
        else:
            param.requires_grad = False
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {trainable:,} / {total:,} ({100*trainable/total:.1f}% — layers 4-5 + classification head)", flush=True)

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    y_dev_true = [x["label_id"] for x in dev_items]
    best_dev_f1 = -1.0
    best_epoch = 0
    training_log: list[dict[str, Any]] = []
    model_dir = TASK4_DIR / "meeting_model"
    model_dir.mkdir(parents=True, exist_ok=True)

    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(out.loss.item())
        avg_loss = total_loss / max(len(train_loader), 1)
        dev_preds, _ = predict_loader(model, dev_loader, device)
        dev_metrics = compute_macro_and_per_class_metrics(y_dev_true, dev_preds, label_names)
        entry = {
            "epoch": ep,
            "train_loss": round(avg_loss, 4),
            "dev_macro_f1": dev_metrics["macro_f1"],
            "dev_accuracy": dev_metrics["accuracy"],
        }
        training_log.append(entry)
        print(f"  Epoch {ep}/{epochs}: loss={avg_loss:.4f}, dev_macro_f1={dev_metrics['macro_f1']:.4f}, dev_acc={dev_metrics['accuracy']:.4f}")
        if dev_metrics["macro_f1"] > best_dev_f1:
            best_dev_f1 = dev_metrics["macro_f1"]
            best_epoch = ep
            model.save_pretrained(model_dir)
            tokenizer.save_pretrained(model_dir)

    # 3. Load best dev-selected checkpoint and evaluate on public_eval
    best_model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    ft_preds, ft_confs = predict_loader(best_model, eval_loader, device)
    ft_metrics = compute_macro_and_per_class_metrics(y_eval_true, ft_preds, label_names)
    print(f"  Fine-tuned (epoch {best_epoch}) public_eval macro-F1={ft_metrics['macro_f1']:.4f}, acc={ft_metrics['accuracy']:.4f}")

    # Save per-span public_eval predictions (both initial and fine-tuned)
    pred_path = TASK4_DIR / "public_eval_predictions.jsonl"
    with pred_path.open("w", encoding="utf-8") as f:
        for row, ip, ic, fp, fc in zip(eval_items, init_preds, init_confs, ft_preds, ft_confs):
            f.write(
                json.dumps(
                    {
                        "meeting_id": row["meeting_id"],
                        "source_file": row["source_file"],
                        "span_id": row["span_id"],
                        "speaker": row["speaker"],
                        "offset_start": row["offset_start"],
                        "offset_end": row["offset_end"],
                        "text": row["text"],
                        "gold_label": row["label_name"],
                        "initial_pred": id_to_name[ip],
                        "initial_conf": round(float(ic), 4),
                        "finetuned_pred": id_to_name[fp],
                        "finetuned_conf": round(float(fc), 4),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    # 4. Generate Client A minutes from fine-tuned predictions on client_a_meeting.txt
    ca_indices = [i for i, r in enumerate(eval_items) if "client_a_meeting.txt" in r["source_file"]]
    ca_rows = [eval_items[i] for i in ca_indices]
    ca_preds = [ft_preds[i] for i in ca_indices]
    ca_confs = [ft_confs[i] for i in ca_indices]
    ca_minutes = generate_minutes_from_predictions(ca_rows, ca_preds, ca_confs, id_to_name)
    (TASK4_DIR / "client_a_minutes.json").write_text(
        json.dumps(ca_minutes, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    report = {
        "model_name": MEETING_MODEL_NAME,
        "initial_baseline_explanation": (
            "Same DistilBERT encoder loaded with a freshly initialized 12-label linear classification head "
            "(no task fine-tuning). Evaluated on the exact same spans, context window, and label mapping."
        ),
        "context_strategy": f"Previous {CONTEXT_BEFORE_CHARS} chars + target span + next {CONTEXT_AFTER_CHARS} chars (max_len={MAX_SEQ_LEN}).",
        "splits": {
            "train_spans": len(train_items),
            "dev_spans": len(dev_items),
            "public_eval_spans": len(eval_items),
        },
        "hyperparameters": {"epochs": epochs, "batch_size": batch_size, "lr": lr, "seed": seed},
        "best_epoch_on_dev": best_epoch,
        "best_dev_macro_f1": round(best_dev_f1, 4),
        "training_log": training_log,
        "initial_baseline_public_eval": init_metrics,
        "finetuned_public_eval": ft_metrics,
        "macro_f1_delta": round(ft_metrics["macro_f1"] - init_metrics["macro_f1"], 4),
        "label_order": label_names,
    }
    (TASK4_DIR / "meeting_eval_results.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    res = run_task4_meeting_pipeline()
    print("Task 4 Part 2 complete!")
    print(f"  Macro-F1: {res['initial_baseline_public_eval']['macro_f1']:.4f} -> {res['finetuned_public_eval']['macro_f1']:.4f} (delta={res['macro_f1_delta']:+.4f})")
