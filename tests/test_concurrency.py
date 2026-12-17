"""Slow speech, indexing and model calls must not stall unrelated requests, and heavy work is capped."""

import asyncio
import threading
import time

import httpx
from fastapi.testclient import TestClient

from app import main
from app.main import create_app

QUESTION = {"question": "What did we decide about the database?", "meeting_id": "product-sync-billing"}
AUDIO = {"audio": ("speech.webm", b"fake-audio", "audio/webm")}


def _app(tmp_path, model, **limits):
    return create_app(data_dir=tmp_path, seed=False, llm=model, frontend_dir=tmp_path / "none", **limits)


def _client(app):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test", timeout=10)


def _blocking(started, release, result):
    def run(*_args, **_kwargs):
        started.set()
        release.wait(5)
        return result

    return run


def test_slow_transcription_does_not_block_other_requests(tmp_path, scripted, monkeypatch):
    started, release = threading.Event(), threading.Event()
    monkeypatch.setattr(main, "transcribe_bytes", _blocking(started, release, "hello there"))
    app = _app(tmp_path, scripted())

    async def scenario():
        async with _client(app) as client:
            job = asyncio.create_task(client.post("/api/transcribe", files=AUDIO))
            try:
                assert await asyncio.to_thread(started.wait, 5)
                began = time.perf_counter()
                other = await client.get("/api/meetings")
                elapsed = time.perf_counter() - began
                still_running = not job.done()
            finally:
                release.set()
            return other, elapsed, still_running, await job

    other, elapsed, still_running, transcribed = asyncio.run(scenario())
    assert other.status_code == 200
    assert still_running, "transcription finished before the other request was served"
    assert elapsed < 1.0
    assert transcribed.json() == {"text": "hello there"}


def test_upload_indexing_does_not_block_health(tmp_path, scripted):
    started, release = threading.Event(), threading.Event()
    app = _app(tmp_path, scripted())
    app.state.service.ingest_text = _blocking(started, release, {"id": "slow"})

    async def scenario():
        async with _client(app) as client:
            job = asyncio.create_task(
                client.post("/api/meetings/upload", files={"file": ("notes.txt", b"Priya: hi", "text/plain")})
            )
            try:
                assert await asyncio.to_thread(started.wait, 5)
                health = await client.get("/api/health")
                still_running = not job.done()
            finally:
                release.set()
            return health, still_running, await job

    health, still_running, uploaded = asyncio.run(scenario())
    assert health.status_code == 200
    assert still_running
    assert uploaded.json() == {"id": "slow"}


def test_questions_over_the_limit_wait_for_a_slot(tmp_path, scripted):
    class Gated(scripted):
        def __init__(self):
            super().__init__(cite=["postgres"])
            self.active = 0
            self.peak = 0
            self.lock = threading.Lock()
            self.release = threading.Event()

        def chat_json(self, system, user, schema):
            with self.lock:
                self.active += 1
                self.peak = max(self.peak, self.active)
            self.release.wait(5)
            with self.lock:
                self.active -= 1
            return super().chat_json(system, user, schema)

    model = Gated()
    app = _app(tmp_path, model, ask_slots=2)
    app.state.service.seed_samples()

    async def scenario():
        async with _client(app) as client:
            jobs = [asyncio.create_task(client.post("/api/ask", json=QUESTION)) for _ in range(5)]
            try:
                for _ in range(100):
                    if model.active == 2:
                        break
                    await asyncio.sleep(0.05)
                await asyncio.sleep(0.3)
                health = await client.get("/api/health")
            finally:
                model.release.set()
            return health, await asyncio.gather(*jobs)

    health, answers = asyncio.run(scenario())
    assert model.peak == 2
    assert health.json()["slots"]["asks"] == {"busy": 2, "size": 2}
    assert [answer.status_code for answer in answers] == [200] * 5
    assert all(answer.json()["grounded"] for answer in answers)


def test_busy_transcription_gets_503_after_waiting(tmp_path, scripted, monkeypatch):
    started, release = threading.Event(), threading.Event()
    monkeypatch.setattr(main, "transcribe_bytes", _blocking(started, release, "first"))
    app = _app(tmp_path, scripted(), speech_slots=1, queue_wait=0.2)

    async def scenario():
        async with _client(app) as client:
            first = asyncio.create_task(client.post("/api/transcribe", files=AUDIO))
            try:
                assert await asyncio.to_thread(started.wait, 5)
                second = await client.post("/api/transcribe", files=AUDIO)
            finally:
                release.set()
            return await first, second

    first, second = asyncio.run(scenario())
    assert first.status_code == 200
    assert second.status_code == 503
    assert second.headers["retry-after"] == "5"


def test_same_title_uploads_in_parallel_keep_separate_ids(tmp_path, scripted):
    app = _app(tmp_path, scripted())

    async def scenario():
        async with _client(app) as client:
            bodies = [{"title": "Standup", "text": f"Mei: Item number {n}."} for n in range(5)]
            return await asyncio.gather(*(client.post("/api/meetings", json=body) for body in bodies))

    responses = asyncio.run(scenario())
    ids = sorted(response.json()["id"] for response in responses)
    assert ids == ["standup", "standup-2", "standup-3", "standup-4", "standup-5"]
    assert len(app.state.service.list_meetings()) == 5


def test_live_stream_limit_rejects_extra_sockets(tmp_path, scripted, monkeypatch):
    class Session:
        def __init__(self, recognizer):
            pass

        def finish(self):
            return {"committed": "", "partial": "", "done": True}

    monkeypatch.setattr(main, "get_recognizer", lambda _path: object())
    monkeypatch.setattr(main, "ZipformerSession", Session)
    app = _app(tmp_path, scripted(), stream_slots=1)
    with TestClient(app) as client:
        with client.websocket_connect("/api/transcribe/stream") as first:
            assert first.receive_json() == {"status": "loading"}
            assert first.receive_json()["status"] == "ready"
            with client.websocket_connect("/api/transcribe/stream") as second:
                assert "Too many" in second.receive_json()["error"]
            first.send_text("stop")
