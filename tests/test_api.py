from pathlib import Path

from fastapi.testclient import TestClient

from app.main import create_app

ROOT = Path(__file__).resolve().parents[1]


def _client(tmp_path):
    app = create_app(data_dir=tmp_path, seed=True)
    return TestClient(app)


def test_samples_answer_database_and_alert(tmp_path):
    with _client(tmp_path) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["embeddings"] == "all-MiniLM-L6-v2-onnx"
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

        france = client.post(
            "/api/ask",
            json={"question": "What is the capital of France?"},
        ).json()
        assert france["grounded"] is False


def test_upload_plain_note_delete_and_reject_empty(tmp_path):
    with _client(tmp_path) as client:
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


def test_transcribe_empty_audio_is_rejected(tmp_path, monkeypatch):
    with _client(tmp_path) as client:
        response = client.post(
            "/api/transcribe",
            files={"audio": ("speech.webm", b"", "audio/webm")},
        )
        assert response.status_code == 400


def test_sample_file_round_trip(tmp_path):
    sample = (ROOT / "sample_transcripts" / "checkout-latency-review.txt").read_bytes()
    with _client(tmp_path) as client:
        # Replace the seeded meeting by uploading the same bytes under a new title.
        response = client.post(
            "/api/meetings/upload",
            files={"file": ("notes.txt", sample, "text/plain")},
            data={"title": "Uploaded incident"},
        )
        assert response.status_code == 200
        body = response.json()
        assert any(item["owner"] == "Sam" for item in body["actions"])
