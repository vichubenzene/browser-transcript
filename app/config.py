"""Paths and runtime settings. Environment variables win over `.env` in the repo root."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent.parent


def _load_env_file() -> dict[str, str]:
    path = ROOT / ".env"
    if not path.is_file():
        return {}
    loaded = dotenv_values(path)
    return {key: value for key, value in loaded.items() if value is not None}


_ENV = _load_env_file()


def _get(key: str, default: str = "") -> str:
    value = os.environ.get(key, _ENV.get(key))
    if value is None or not str(value).strip():
        return default
    return str(value).strip()


DATA_DIR = (ROOT / _get("DATA_DIR", "data")).resolve()
SAMPLES_DIR = ROOT / "sample_transcripts"
FRONTEND_DIST = ROOT / "frontend" / "dist"

WHISPER_MODEL = _get("WHISPER_MODEL", "tiny")
WHISPER_LANGUAGE = _get("WHISPER_LANGUAGE", "en")
OLLAMA_BASE_URL = _get("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
OLLAMA_MODEL = _get("OLLAMA_MODEL", "qwen3:4b")
OLLAMA_TIMEOUT = float(_get("OLLAMA_TIMEOUT", "120"))

# Per-process limits for the expensive paths. Requests over the limit wait up to
# QUEUE_WAIT_SECONDS for a slot, then get a 503 with Retry-After.
MAX_CONCURRENT_ASKS = int(_get("MAX_CONCURRENT_ASKS", "2"))
MAX_CONCURRENT_TRANSCRIPTIONS = int(_get("MAX_CONCURRENT_TRANSCRIPTIONS", "1"))
MAX_SPEECH_STREAMS = int(_get("MAX_SPEECH_STREAMS", "4"))
QUEUE_WAIT_SECONDS = float(_get("QUEUE_WAIT_SECONDS", "30"))

MAX_TRANSCRIPT_CHARS = int(_get("MAX_TRANSCRIPT_CHARS", "400000"))
MAX_AUDIO_MB = int(_get("MAX_AUDIO_MB", "25"))
MAX_AUDIO_BYTES = MAX_AUDIO_MB * 1024 * 1024

# Renaming the collection leaves the existing index behind, so it is not a setting.
COLLECTION_NAME = "meeting-chunks"
