from app.analyst import answer_question, classify_intent, content_terms


def test_intent_and_terms():
    assert classify_intent("What are the action items?") == "actions"
    assert classify_intent("What did we decide about the database?") == "decisions"
    assert content_terms("What did we decide about the database?", "decisions") == ["database"]


def test_decision_in_the_same_passage_as_the_topic_is_kept():
    decisions = [
        {
            "speaker": "Priya",
            "timestamp": "00:01:15",
            "seconds": 75,
            "text": "Agreed. We decided to use Postgres for billing. SQLite stays only for local tests.",
            "meeting_id": "product-sync-billing",
            "meeting_title": "Product sync — billing",
        },
        {
            "speaker": "Priya",
            "timestamp": "00:03:28",
            "seconds": 208,
            "text": "One more decision. We will not offer annual plans in this launch.",
            "meeting_id": "product-sync-billing",
            "meeting_title": "Product sync — billing",
        },
    ]
    passage = (
        "[00:00:18–00:01:15] Speakers: Priya, Luis\n"
        "Priya (00:00:18): Today we need a call on the billing database.\n"
        "Priya (00:01:15): Agreed. We decided to use Postgres for billing. SQLite stays only for local tests."
    )
    result = answer_question(
        "What did we decide about the database?",
        decisions=decisions,
        actions=[],
        hits=[
            {
                "document": passage,
                "distance": 0.4,
                "meeting_id": "product-sync-billing",
                "meeting_title": "Product sync — billing",
            }
        ],
        scope_label="Product sync — billing",
        speakers=["Priya", "Luis"],
    )
    assert result["grounded"] is True
    assert len(result["points"]) == 1
    assert "Postgres" in result["points"][0]["text"]


def test_unrelated_question_abstains():
    result = answer_question(
        "What is the capital of France?",
        decisions=[],
        actions=[],
        hits=[
            {
                "document": "Priya (00:01:15): We decided to use Postgres for billing.",
                "distance": 0.9,
                "meeting_id": "m",
                "meeting_title": "Billing",
            }
        ],
        scope_label="Billing",
        speakers=["Priya"],
    )
    assert result["grounded"] is False
    assert result["points"] == []
    assert "system prompt" not in result["answer"].lower()
