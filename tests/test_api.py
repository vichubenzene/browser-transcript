from pathlib import Path

from fastapi.testclient import TestClient

from app.llm import LLMError
from app.main import create_app

ROOT = Path(__file__).resolve().parents[1]


def _client(tmp_path, model, frontend_dir=None):
    app = create_app(
        data_dir=tmp_path,
        seed=True,
        llm=model,
        frontend_dir=frontend_dir or tmp_path / "no-frontend",
    )
    return TestClient(app)


def test_samples_answer_database_and_alert(tmp_path, scripted):
    model = scripted(cite=["postgres", "[action", "alert"])
    with _client(tmp_path, model) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["embeddings"] == "all-MiniLM-L6-v2-onnx"
        assert health.json()["llm"]["model"] == "scripted"
        meetings = client.get("/api/meetings").json()["meetings"]
        assert {item["id"] for item in meetings} >= {
            "product-sync-billing",
            "checkout-latency-review",
        }

        database = client.post(
            "/api/ask",
            json={
                "question": "What did we decide about the database?",
                "meeting_id": "product-sync-billing",
            },
        ).json()
        assert database["grounded"] is True
        assert database["phrased_by"] == "scripted"
        blob = " ".join(point["text"] for point in database["points"])
        assert "Postgres" in blob

        actions = client.post(
            "/api/ask",
            json={"question": "What are the action items?", "meeting_id": "product-sync-billing"},
        ).json()
        owners = {point["owner"] for point in actions["points"]}
        assert "Luis" in owners

        alert = client.post(
            "/api/ask",
            json={"question": "Who is updating the alert rule?"},
        ).json()
        assert any("alert" in point["text"].lower() for point in alert["points"])

        asked = len(model.prompts)
        france = client.post(
            "/api/ask",
            json={"question": "What is the capital of France?"},
        ).json()
        assert france["grounded"] is False
        assert len(model.prompts) == asked


def test_ready_needs_the_model_and_writable_storage(tmp_path, scripted):
    class NotPulled(scripted):
        def status(self):
            return {"reachable": True, "model": "qwen3:4b", "model_ready": False}

    with _client(tmp_path / "a", scripted()) as client:
        ready = client.get("/api/ready")
        assert ready.status_code == 200
        assert ready.json()["storage"]["writable"] is True
        assert ready.json()["storage"]["chunks"] > 0
    with _client(tmp_path / "b", NotPulled()) as client:
        assert client.get("/api/health").status_code == 200
        not_ready = client.get("/api/ready")
        assert not_ready.status_code == 503
        assert not_ready.json()["llm"]["model_ready"] is False


def test_ollama_failure_is_a_503(tmp_path, scripted):
    class Down(scripted):
        def chat_json(self, system, user, schema):
            raise LLMError("Could not reach Ollama.")

    with _client(tmp_path, Down()) as client:
        response = client.post("/api/ask", json={"question": "What did we decide about the database?"})
        assert response.status_code == 503
        assert "Ollama" in response.json()["detail"]


def test_upload_plain_note_delete_and_reject_empty(tmp_path, scripted):
    with _client(tmp_path, scripted()) as client:
        created = client.post(
            "/api/meetings",
            json={"title": "Voice note", "text": "We should revisit pricing next week."},
        )
        assert created.status_code == 200
        meeting_id = created.json()["id"]
        assert created.json()["timed"] is False

        detail = client.get(f"/api/meetings/{meeting_id}")
        assert "pricing" in detail.json()["transcript"]

        removed = client.delete(f"/api/meetings/{meeting_id}")
        assert removed.status_code == 200
        assert client.get(f"/api/meetings/{meeting_id}").status_code == 404

        rejected = client.post("/api/meetings", json={"title": "Nope", "text": "   "})
        assert rejected.status_code == 400


def test_same_title_does_not_overwrite(tmp_path, scripted):
    with _client(tmp_path, scripted()) as client:
        first = client.post("/api/meetings", json={"title": "Billing sync", "text": "Priya: We keep Postgres."})
        second = client.post("/api/meetings", json={"title": "Billing sync", "text": "Luis: We move to MySQL."})
        third = client.post("/api/meetings", json={"title": "Billing sync", "text": "Mei: Undecided."})
        ids = [response.json()["id"] for response in (first, second, third)]
        assert ids == ["billing-sync", "billing-sync-2", "billing-sync-3"]
        assert "Postgres" in client.get("/api/meetings/billing-sync").json()["transcript"]
        assert "MySQL" in client.get("/api/meetings/billing-sync-2").json()["transcript"]
        listed = {item["id"] for item in client.get("/api/meetings").json()["meetings"]}
        assert set(ids) <= listed


def test_transcribe_empty_audio_is_rejected(tmp_path, scripted):
    with _client(tmp_path, scripted()) as client:
        response = client.post(
            "/api/transcribe",
            files={"audio": ("speech.webm", b"", "audio/webm")},
        )
        assert response.status_code == 400


def test_sample_file_round_trip(tmp_path, scripted):
    sample = (ROOT / "sample_transcripts" / "checkout-latency-review.txt").read_bytes()
    with _client(tmp_path, scripted()) as client:
        response = client.post(
            "/api/meetings/upload",
            files={"file": ("notes.txt", sample, "text/plain")},
            data={"title": "Uploaded incident"},
        )
        assert response.status_code == 200
        body = response.json()
        assert any(item["owner"] == "Sam" for item in body["actions"])


def test_serves_react_build(tmp_path, scripted):
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<div id=\"root\"></div>", encoding="utf-8")
    (dist / "assets" / "app.js").write_text("console.log(1)", encoding="utf-8")
    with _client(tmp_path / "data", scripted(), frontend_dir=dist) as client:
        assert "root" in client.get("/").text
        assert client.get("/assets/app.js").status_code == 200


def test_missing_build_explains_how_to_build(tmp_path, scripted):
    with _client(tmp_path, scripted()) as client:
        response = client.get("/")
        assert response.status_code == 503
        assert "npm run build" in response.text
