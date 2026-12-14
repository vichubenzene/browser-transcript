from pathlib import Path

from app.parser import parse_transcript
from app.signals import extract_items

ROOT = Path(__file__).resolve().parents[1]


def test_decisions_and_actions_from_billing_sync():
    text = (ROOT / "sample_transcripts" / "product-sync-billing.txt").read_text(encoding="utf-8")
    parsed = parse_transcript(text)
    decisions, actions = extract_items(
        parsed.turns, meeting_id="product-sync-billing", meeting_title="Product sync — billing"
    )
    decision_text = " ".join(item["text"] for item in decisions)
    assert "Postgres" in decision_text
    assert "annual plans" in decision_text
    assert "integer cents" in decision_text
    owners = {item["owner"]: item["due"] for item in actions}
    assert owners["Luis"] == "Thursday"
    assert owners["Mei"] == "Wednesday"
    assert owners["Omar"] in {"Thursday noon", ""}
    assert any(item["owner"] == "Omar" and "email" in item["text"] for item in actions)


def test_question_about_a_decision_is_not_tagged():
    text = "[00:01:02] Anika: Did we decide on a cause?"
    parsed = parse_transcript(text)
    decisions, actions = extract_items(parsed.turns, meeting_id="x", meeting_title="x")
    assert decisions == []
    assert actions == []


def test_decision_label_and_named_request():
    text = """[00:01:40] Anika: Decision: we will add the sku index in production today.
[00:02:22] Anika: Priya is not here. Sam, can you tell her the status page note is hers?
"""
    parsed = parse_transcript(text)
    decisions, actions = extract_items(parsed.turns, meeting_id="x", meeting_title="x")
    assert len(decisions) == 1
    assert "sku index" in decisions[0]["text"]
    assert actions[0]["owner"] == "Sam"
    assert actions[0]["speaker"] == "Anika"


def test_addressed_request_sets_owner():
    text = "[00:02:22] Anika: Sam, can you tell her the status page note is hers?"
    parsed = parse_transcript(text)
    _decisions, actions = extract_items(parsed.turns, meeting_id="x", meeting_title="x")
    assert actions[0]["owner"] == "Sam"
    assert actions[0]["speaker"] == "Anika"
