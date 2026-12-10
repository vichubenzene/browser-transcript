"""Paths and runtime settings. Values come from `.env` in the repo root."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import dotenv_values

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parent.parent


def _load_env_file() -> dict[str, str]:
    path = ROOT / ".env"
    if not path.is_file():
        return {}
    loaded = dotenv_values(path)
    return {key: value for key, value in loaded.items() if value is not None}


_ENV = _load_env_file()


def _get(key: str, default: str = "") -> str:
    value = _ENV.get(key)
    if value is None or not str(value).strip():
        return default
    return str(value).strip()


DATA_DIR = Path(_get("DATA_DIR", str(ROOT / "data"))).resolve()
SAMPLES_DIR = ROOT / "sample_transcripts"
STATIC_DIR = Path(__file__).resolve().parent / "static"

WHISPER_MODEL = _get("WHISPER_MODEL", "tiny")
WHISPER_LANGUAGE = _get("WHISPER_LANGUAGE", "en")
OLLAMA_BASE_URL = _get("OLLAMA_BASE_URL", "").rstrip("/")
OLLAMA_MODEL = _get("OLLAMA_MODEL", "llama3.2")

MAX_TRANSCRIPT_CHARS = 400_000
MAX_AUDIO_BYTES = 25 * 1024 * 1024
COLLECTION_NAME = "meeting-chunks"
