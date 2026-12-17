"""HTTP API and the single-page UI."""

from __future__ import annotations

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.config import (
    DATA_DIR,
    FRONTEND_DIST,
    MAX_AUDIO_BYTES,
    MAX_AUDIO_MB,
    MAX_CONCURRENT_ASKS,
    MAX_CONCURRENT_TRANSCRIPTIONS,
    MAX_SPEECH_STREAMS,
    MAX_TRANSCRIPT_CHARS,
    QUEUE_WAIT_SECONDS,
    WHISPER_LANGUAGE,
    WHISPER_MODEL,
)
from app.llm import ChatModel, LLMError
from app.parser import TranscriptFormatError
from app.schemas import AskIn, AskOut, MeetingTextIn
from app.service import MeetingService
from app.transcribe import TranscribeError, transcribe_bytes
from app.zipformer import TranscribeError as ZipformerError
from app.zipformer import ZipformerSession, get_recognizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
log = logging.getLogger("quorum.access")

_AUDIO_SUFFIXES = {".webm", ".wav", ".mp3", ".m4a", ".ogg", ".mp4", ".mpeg", ".mpga"}


class Slots:
    """At most `size` jobs at once in this process. Others wait up to `wait` seconds, then get a 503."""

    def __init__(self, size: int, wait: float, what: str) -> None:
        self.size = max(1, size)
        self.wait = wait
        self.what = what
        self.busy = 0
        self._free = asyncio.Semaphore(self.size)

    def full(self) -> bool:
        return self.busy >= self.size

    @asynccontextmanager
    async def hold(self):
        try:
            await asyncio.wait_for(self._free.acquire(), timeout=self.wait)
        except asyncio.TimeoutError:
            raise HTTPException(
                503,
                f"Too many {self.what} in progress. Try again shortly.",
                headers={"Retry-After": "5"},
            ) from None
        self.busy += 1
        try:
            yield
        finally:
            self.busy -= 1
            self._free.release()

    def status(self) -> dict[str, int]:
        return {"busy": self.busy, "size": self.size}


def create_app(
    *,
    data_dir: Path | None = None,
    seed: bool = True,
    llm: ChatModel | None = None,
    frontend_dir: Path = FRONTEND_DIST,
    ask_slots: int = MAX_CONCURRENT_ASKS,
    speech_slots: int = MAX_CONCURRENT_TRANSCRIPTIONS,
    stream_slots: int = MAX_SPEECH_STREAMS,
    queue_wait: float = QUEUE_WAIT_SECONDS,
) -> FastAPI:
    service = MeetingService(data_dir or DATA_DIR, llm=llm)
    asks = Slots(ask_slots, queue_wait, "questions")
    speech = Slots(speech_slots, queue_wait, "transcriptions")
    streams = Slots(stream_slots, queue_wait, "live transcriptions")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.seed_on_start:
            await asyncio.to_thread(app.state.service.seed_samples)
        yield

    app = FastAPI(
        title="Analyze meeting",
        summary="Ask questions about meeting transcripts. Retrieval, answers and speech-to-text run locally.",
        lifespan=lifespan,
    )
    app.state.service = service
    app.state.seed_on_start = seed

    @app.middleware("http")
    async def access_log(request, call_next):
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            log.exception("%s %s failed", request.method, request.url.path)
            raise
        elapsed = (time.perf_counter() - started) * 1000
        log.info("%s %s %s %.1fms", request.method, request.url.path, response.status_code, elapsed)
        return response

    @app.get("/api/health")
    def health():
        return {
            "status": "ok",
            "embeddings": "all-MiniLM-L6-v2-onnx",
            "whisper_model": WHISPER_MODEL,
            "asr": "zipformer-en-20m-streaming",
            "llm": service.llm.status(),
            "meetings": len(service.list_meetings()),
            "slots": {"asks": asks.status(), "transcriptions": speech.status(), "streams": streams.status()},
        }

    @app.get("/api/ready")
    def ready():
        """200 only when answers can be served: storage is writable and Ollama has the model."""
        llm_status = service.llm.status()
        storage = service.storage_status()
        is_ready = bool(llm_status["reachable"] and llm_status["model_ready"] and storage["writable"])
        return JSONResponse(
            {"ready": is_ready, "llm": llm_status, "storage": storage},
            status_code=200 if is_ready else 503,
        )

    @app.get("/api/stats")
    def stats():
        return {
            **service.stats,
            "meetings": len(service.list_meetings()),
        }

    @app.get("/api/meetings")
    def list_meetings():
        return {"meetings": service.list_meetings()}

    @app.get("/api/meetings/{meeting_id}")
    def get_meeting(meeting_id: str):
        try:
            record = service.get_meeting(meeting_id)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        if record is None:
            raise HTTPException(404, "No meeting with that id.")
        return record

    @app.delete("/api/meetings/{meeting_id}")
    def delete_meeting(meeting_id: str):
        try:
            removed = service.delete_meeting(meeting_id)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        if not removed:
            raise HTTPException(404, "No meeting with that id.")
        return {"deleted": meeting_id}

    @app.post("/api/meetings")
    def create_from_text(body: MeetingTextIn):
        try:
            return service.ingest_text(body.text, title=body.title.strip(), source_name="pasted.txt")
        except TranscriptFormatError as exc:
            raise HTTPException(400, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/meetings/upload")
    async def create_from_file(
        file: UploadFile = File(...),
        title: str = Form(""),
    ):
        raw = await file.read()
        if len(raw) > MAX_TRANSCRIPT_CHARS:
            raise HTTPException(413, f"That file is larger than the {MAX_TRANSCRIPT_CHARS:,} character limit.")
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise HTTPException(400, "Upload a UTF-8 text file.") from exc
        try:
            return await asyncio.to_thread(
                service.ingest_text,
                text,
                title=title.strip(),
                source_name=file.filename or "upload.txt",
            )
        except TranscriptFormatError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/samples")
    def load_samples():
        added = service.seed_samples()
        return {"added": added, "meetings": service.list_meetings()}

    @app.post("/api/ask", response_model=AskOut)
    async def ask(body: AskIn):
        meeting_id = (body.meeting_id or "").strip() or None
        try:
            async with asks.hold():
                return await asyncio.to_thread(service.ask, body.question, meeting_id)
        except KeyError as exc:
            raise HTTPException(404, "No meeting with that id.") from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except LLMError as exc:
            raise HTTPException(503, str(exc)) from exc

    @app.post("/api/transcribe")
    async def transcribe(audio: UploadFile = File(...)):
        raw = await audio.read()
        if len(raw) > MAX_AUDIO_BYTES:
            raise HTTPException(413, f"Recording is larger than {MAX_AUDIO_MB} MB.")
        suffix = Path(audio.filename or "speech.webm").suffix.lower()
        if suffix not in _AUDIO_SUFFIXES:
            suffix = ".webm"
        language = WHISPER_LANGUAGE or None
        try:
            async with speech.hold():
                text = await asyncio.to_thread(
                    transcribe_bytes,
                    raw,
                    suffix=suffix,
                    model_name=WHISPER_MODEL,
                    download_root=service.data_dir / "whisper",
                    language=language,
                )
        except TranscribeError as exc:
            raise HTTPException(400, str(exc)) from exc
        service.note_transcription()
        return {"text": text}

    @app.websocket("/api/transcribe/stream")
    async def stream_transcribe(websocket: WebSocket):
        await websocket.accept()
        if streams.full():
            await websocket.send_json({"error": "Too many live transcriptions right now. Try again shortly."})
            await websocket.close()
            return
        async with streams.hold():
            await _stream(websocket)

    async def _stream(websocket: WebSocket) -> None:
        try:
            await websocket.send_json({"status": "loading"})
            recognizer = await asyncio.to_thread(get_recognizer, service.data_dir / "models")
            session = ZipformerSession(recognizer)
            await websocket.send_json({"status": "ready", "committed": "", "partial": ""})
            while True:
                message = await websocket.receive()
                if message["type"] == "websocket.disconnect":
                    break
                if message.get("text") == "stop":
                    payload = await asyncio.to_thread(session.finish)
                    service.note_transcription()
                    await websocket.send_json(payload)
                    break
                data = message.get("bytes")
                if data:
                    payload = await asyncio.to_thread(session.accept_pcm, data)
                    await websocket.send_json(payload)
        except WebSocketDisconnect:
            return
        except (ZipformerError, Exception) as exc:
            log.exception("Zipformer stream failed")
            try:
                await websocket.send_json({"error": str(exc)})
            except Exception:
                return

    index_html = frontend_dir / "index.html"
    if (frontend_dir / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=frontend_dir / "assets"), name="assets")

    @app.get("/", response_model=None)
    def index():
        if index_html.is_file():
            return FileResponse(index_html)
        return HTMLResponse(
            "<p>The React UI is not built. Run <code>npm install && npm run build</code> "
            "in <code>frontend/</code>, or use <code>npm run dev</code> on port 5173.</p>",
            status_code=503,
        )

    return app


def __getattr__(name: str):
    # uvicorn app.main:app — built on first use so tests can import create_app
    # without opening the default data directory.
    if name == "app":
        application = create_app()
        globals()["app"] = application
        return application
    raise AttributeError(name)
