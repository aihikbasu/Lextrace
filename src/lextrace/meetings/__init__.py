"""LoRA + class-weighted focal-loss contextual meeting role classification."""

from lextrace.meetings.classifier import (
    build_lora_meeting_model,
    build_structured_minutes,
    format_contextual_span,
)

__all__ = [
    "build_lora_meeting_model",
    "build_structured_minutes",
    "format_contextual_span",
]
