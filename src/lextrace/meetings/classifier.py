"""Novelty #4: Speaker- & position-aware contextual classifier with optional LoRA adapters."""
from __future__ import annotations

import re
from typing import Any

_CANCEL_RE = re.compile(
    r"\b(?:cancel|cancelled|withdraw|withdrawn|hold\s+off|do\s+not\s+send|don't\s+send|"
    r"ignore|superseded|instead|revised|postpone)\b",
    re.IGNORECASE,
)
_PERSON_RE = re.compile(r"\b(?:Advocate\s+[A-Z][a-z]+|Counsel|Partner|Analyst|[A-Z][a-z]{2,12}(?=\s+(?:will|to|should)\b))")
_DATE_RE = re.compile(
    r"\b(?:\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)(?:\s+\d{4})?"
    r"|Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday|tomorrow|next\s+\w+)\b",
    re.IGNORECASE,
)


def format_contextual_span(
    transcript: str,
    offset_start: int,
    offset_end: int,
    span_text: str,
    *,
    speaker: str | None = None,
    turn_index: int | None = None,
    total_turns: int | None = None,
    prev_chars: int = 120,
    next_chars: int = 80,
) -> str:
    """Format a meeting span with speaker, discourse position, and surrounding context."""
    prev_ctx = re.sub(r"\s+", " ", transcript[max(0, offset_start - prev_chars) : offset_start]).strip()
    next_ctx = re.sub(r"\s+", " ", transcript[offset_end : min(len(transcript), offset_end + next_chars)]).strip()
    target = re.sub(r"\s+", " ", span_text).strip()

    pos_tag = "unknown"
    if turn_index is not None and total_turns and total_turns > 0:
        ratio = turn_index / total_turns
        pos_tag = "early" if ratio <= 0.33 else ("mid" if ratio <= 0.67 else "late")

    spk = speaker or "unknown"
    return (
        f"Speaker: {spk} | Position: {pos_tag} | "
        f"Prev: {prev_ctx} | Target: {target} | Next: {next_ctx}"
    )


def build_lora_meeting_model(
    model_name: str = "distilbert-base-uncased",
    num_labels: int = 12,
    *,
    id2label: dict[int, str] | None = None,
    label2id: dict[str, int] | None = None,
    lora_r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.1,
):
    """Wrap a pretrained sequence classifier with PEFT LoRA adapters (optional ML dependency)."""
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForSequenceClassification

    base = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
    )
    target_modules = ["q_lin", "v_lin"] if "distilbert" in model_name.lower() else ["query", "value"]
    cfg = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=target_modules,
    )
    return get_peft_model(base, cfg)


def build_structured_minutes(predicted_spans: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Convert predicted role spans into source-linked minutes preserving missing fields & revisions."""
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

    for idx, item in enumerate(predicted_spans):
        role = item["predicted_role"]
        txt = item["text"]
        later_txt = " ".join(s["text"] for s in predicted_spans[idx + 1 : idx + 6])
        status_flag = "cancelled_or_revised" if _CANCEL_RE.search(txt) else "active"
        if role in ("DECISION", "ACTION_ITEM") and status_flag == "active" and _CANCEL_RE.search(later_txt):
            w_cur = {w.lower()[:4] for w in re.findall(r"[a-zA-Z]{4,}", txt)}
            w_lat = {w.lower()[:4] for w in re.findall(r"[a-zA-Z]{4,}", later_txt)}
            if len(w_cur & w_lat) >= 2:
                status_flag = "possibly_revised_later"

        entry: dict[str, Any] = {
            "span_id": item.get("span_id"),
            "speaker": item.get("speaker") or "not stated",
            "text": txt,
            "predicted_role": role,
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
            if m_owner:
                assignee = m_owner.group(0)
            elif re.search(r"\b(?:i'll|i\s+will|let\s+me)\b", txt, re.IGNORECASE) and item.get("speaker"):
                assignee = item["speaker"]
            else:
                assignee = "not stated"
            m_dt = _DATE_RE.search(txt)
            entry["assignee"] = assignee
            entry["deadline"] = m_dt.group(0) if m_dt else "not stated"
            sections["pending_actions"].append(entry)
        elif role == "RECOMMENDATION":
            entry["note"] = "Tentative suggestion only — not converted into an active action."
            sections["tentative_recommendations"].append(entry)
        elif role == "OPEN_QUESTION":
            sections["open_questions"].append(entry)
        elif role == "RISK":
            sections["risks"].append(entry)
        elif role in ("SCHEDULED_EVENT", "DEADLINE"):
            sections["scheduled_events_and_deadlines"].append(entry)

    return sections
