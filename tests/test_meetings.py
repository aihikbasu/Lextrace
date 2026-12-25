"""Unit tests for Novelty #4: FocalLoss, class weighting, discourse context & minutes."""
import pytest

from lextrace.meetings import (
    build_structured_minutes,
    format_contextual_span,
)


def test_format_contextual_span_includes_speaker_and_position():
    transcript = "Counsel: We need the ledger. Analyst: The bank ledger is missing. Partner: Request it by Friday."
    target = "The bank ledger is missing."
    s = transcript.index(target)
    e = s + len(target)
    out = format_contextual_span(transcript, s, e, target, speaker="Analyst", turn_index=2, total_turns=3)
    assert "Speaker: Analyst" in out
    assert "Position: mid" in out
    assert "Target: The bank ledger is missing." in out
    assert "Prev:" in out and "Next:" in out


def test_structured_minutes_preserves_missing_fields_and_separates_recommendations():
    spans = [
        {"span_id": "s1", "speaker": "Analyst", "text": "The bank ledger is missing.", "predicted_role": "DOCUMENT_STATUS"},
        {"span_id": "s2", "speaker": "Partner", "text": "Could we also check Section 74?", "predicted_role": "RECOMMENDATION"},
        {"span_id": "s3", "speaker": "Counsel", "text": "I'll send the notice by Friday.", "predicted_role": "ACTION_ITEM"},
        {"span_id": "s4", "speaker": "Partner", "text": "Please verify the invoice.", "predicted_role": "ACTION_ITEM"},
        {"span_id": "s5", "speaker": "Partner", "text": "Hold off on sending the notice until Monday.", "predicted_role": "DECISION"},
    ]
    mins = build_structured_minutes(spans)
    assert len(mins["required_or_missing_documents"]) == 1
    assert len(mins["tentative_recommendations"]) == 1
    assert mins["pending_actions"][0]["assignee"] == "Counsel"
    assert mins["pending_actions"][0]["deadline"] == "Friday"
    assert mins["pending_actions"][1]["assignee"] == "not stated"
    assert mins["pending_actions"][1]["deadline"] == "not stated"
    assert mins["pending_actions"][0]["status_note"] == "possibly_revised_later"


def test_focal_loss_and_class_weights():
    torch = pytest.importorskip("torch")
    from lextrace.meetings.losses import FocalLoss, compute_class_weights

    labels = [0] * 80 + [1] * 15 + [2] * 5
    w = compute_class_weights(labels, num_classes=3, power=0.5, max_weight=4.0)
    assert w.shape == (3,)
    assert w[2] > w[1] > w[0]

    loss_fn = FocalLoss(gamma=2.0, weight=w)
    logits = torch.randn(4, 3, requires_grad=True)
    targets = torch.tensor([0, 1, 2, 2])
    loss = loss_fn(logits, targets)
    assert loss.item() > 0
    loss.backward()
    assert logits.grad is not None
