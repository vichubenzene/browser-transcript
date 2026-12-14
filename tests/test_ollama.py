"""End-to-end answers from the real local model. Skipped when Ollama or the model is missing."""

import pytest
from fastapi.testclient import TestClient

from app.main import create_app

pytestmark = pytest.mark.ollama


@pytest.fixture(scope="module")
def client(tmp_path_factory, ollama):
    app = create_app(data_dir=tmp_path_factory.mktemp("data"), seed=True, llm=ollama)
    with TestClient(app) as test_client:
        yield test_client


def test_health_reports_model_ready(client, ollama):
    llm = client.get("/api/health").json()["llm"]
    assert llm == {"reachable": True, "model": ollama.model, "model_ready": True}


def test_database_decision_cites_postgres(client, ollama):
    body = client.post(
        "/api/ask",
        json={"question": "What did we decide about the database?", "meeting_id": "product-sync-billing"},
    ).json()
    assert body["grounded"] is True
    assert body["phrased_by"] == ollama.model
    assert "postgres" in body["answer"].lower()
    assert any("Postgres" in point["text"] for point in body["points"])


def test_action_items_cite_owners(client):
    body = client.post(
        "/api/ask",
        json={"question": "What are the action items?", "meeting_id": "product-sync-billing"},
    ).json()
    assert body["grounded"] is True
    speakers = {point["speaker"] for point in body["points"]} | {point["owner"] for point in body["points"]}
    assert speakers & {"Luis", "Mei", "Omar"}


def test_off_topic_question_abstains(client):
    body = client.post("/api/ask", json={"question": "What is the capital of France?"}).json()
    assert body["grounded"] is False
    assert body["points"] == []
