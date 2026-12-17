from app.analyst import ABSTAIN, answer_question, build_prompt, classify_intent, content_terms

DECISIONS = [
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
PASSAGE = (
    "[00:00:18–00:01:15] Speakers: Priya, Luis\n"
    "Priya (00:00:18): Today we need a call on the billing database.\n"
    "Priya (00:01:15): Agreed. We decided to use Postgres for billing. SQLite stays only for local tests."
)
HITS = [
    {
        "document": PASSAGE,
        "distance": 0.4,
        "meeting_id": "product-sync-billing",
        "meeting_title": "Product sync — billing",
    }
]


def _ask(model, question="What did we decide about the database?", hits=HITS):
    return answer_question(
        question,
        decisions=DECISIONS,
        actions=[],
        hits=hits,
        scope_label="Product sync — billing",
        llm=model,
    )


def test_intent_and_terms():
    assert classify_intent("What are the action items?") == "actions"
    assert classify_intent("What did we decide about the database?") == "decisions"
    assert content_terms("What did we decide about the database?", "decisions") == ["database"]


def test_prompt_numbers_lines_and_marks_decisions(scripted):
    model = scripted(cite=["postgres"])
    result = _ask(model)
    prompt = model.prompts[0]
    assert "[1] Product sync — billing | Priya (00:01:15) [decision]: Agreed." in prompt
    assert "annual plans" not in prompt
    assert prompt.count("Postgres for billing") == 1
    assert result["grounded"] is True
    assert result["phrased_by"] == "scripted"
    assert [point["text"] for point in result["points"]] == [DECISIONS[0]["text"]]
    assert result["points"][0]["kind"] == "decision"


def test_line_numbers_are_stripped_from_the_answer(scripted):
    model = scripted(
        reply={"answer": "Postgres (line 1), not SQLite [1, 2]. (citations: [1])", "grounded": True, "citations": [1]}
    )
    assert _ask(model)["answer"] == "Postgres, not SQLite."


def test_timestamps_not_in_cited_lines_are_removed(scripted):
    model = scripted(
        reply={
            "answer": "Priya (00:02:44) chose Postgres at 00:01:15. Luis agreed at 00:09:99.",
            "grounded": True,
            "citations": [1],
        }
    )
    assert _ask(model)["answer"] == "Priya chose Postgres at 00:01:15. Luis agreed."


def test_invented_citations_are_dropped(scripted):
    model = scripted(reply={"answer": "Postgres.", "grounded": True, "citations": [1, 99, "x", 1]})
    result = _ask(model)
    assert result["grounded"] is True
    assert len(result["points"]) == 1


def test_answer_without_valid_citation_abstains(scripted):
    model = scripted(reply={"answer": "Luis owns it.", "grounded": True, "citations": [42]})
    result = _ask(model)
    assert result["grounded"] is False
    assert result["answer"] == ABSTAIN
    assert result["points"] == []


def test_model_abstention_is_respected(scripted):
    model = scripted(reply={"answer": "Cannot tell.", "grounded": False, "citations": []})
    assert _ask(model)["grounded"] is False


def test_unrelated_question_abstains_without_calling_the_model(scripted):
    model = scripted(cite=["postgres"])
    result = _ask(
        model,
        question="What is the capital of France?",
        hits=[{**HITS[0], "distance": 0.9}],
    )
    assert result["grounded"] is False
    assert result["points"] == []
    assert model.prompts == []


def test_build_prompt_includes_owner_and_due():
    prompt = build_prompt(
        "What are the action items?",
        "Billing",
        [
            {
                "speaker": "Luis",
                "timestamp": "00:02:02",
                "text": "I'll migrate the schema by Thursday.",
                "meeting_title": "Billing",
                "owner": "Luis",
                "due": "Thursday",
                "kind": "action",
            }
        ],
    )
    assert "[1] Billing | Luis (00:02:02) [action, owner Luis, due Thursday]:" in prompt
    assert prompt.endswith("Question: What are the action items?")
