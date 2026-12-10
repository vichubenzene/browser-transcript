"""Local speech-to-text using OpenAI Whisper weights via faster-whisper.

The official `openai-whisper` package pulls in PyTorch. faster-whisper runs the
same model family (tiny, base, small, …) on CPU with int8 compute, which is
what fits on a laptop.
"""

from __future__ import annotations

import logging
import os
import tempfile
import threading
from pathlib import Path

log = logging.getLogger("quorum.transcribe")

_lock = threading.Lock()
_model = None
_loaded_name: str | None = None


class TranscribeError(RuntimeError):
    pass


def transcribe_bytes(
    payload: bytes,
    *,
    suffix: str,
    model_name: str,
    download_root: Path,
    language: str | None,
) -> str:
    if not payload:
        raise TranscribeError("The recording was empty.")
    download_root.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(suffix=suffix or ".webm")
    os.close(fd)
    path = Path(name)
    try:
        path.write_bytes(payload)
        model = _load(model_name, download_root)
        kwargs = {
            "beam_size": 1,
            "vad_filter": True,
        }
        if language:
            kwargs["language"] = language
        segments, _info = model.transcribe(str(path), **kwargs)
        parts = [segment.text.strip() for segment in segments if segment.text and segment.text.strip()]
        return " ".join(parts).strip()
    except TranscribeError:
        raise
    except Exception as exc:
        raise TranscribeError(f"Whisper could not read that audio ({exc}).") from exc
    finally:
        path.unlink(missing_ok=True)


def _load(model_name: str, download_root: Path):
    global _model, _loaded_name
    with _lock:
        if _model is not None and _loaded_name == model_name:
            return _model
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise TranscribeError(
                "faster-whisper is not installed. Voice capture with the Whisper toggle needs it."
            ) from exc
        log.info("Loading Whisper model %s (first run downloads the weights)", model_name)
        _model = WhisperModel(
            model_name,
            device="cpu",
            compute_type="int8",
            download_root=str(download_root),
        )
        _loaded_name = model_name
        return _model
