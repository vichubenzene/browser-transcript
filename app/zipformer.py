"""Streaming speech-to-text with a local Zipformer transducer (ONNX).

Whisper waits until the recording stops. Zipformer updates a hypothesis while
audio is still arriving, which is what the transcript box needs.
"""

from __future__ import annotations

import logging
import tarfile
import threading
import urllib.request
from pathlib import Path

import numpy as np

log = logging.getLogger("quorum.zipformer")

MODEL_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
    "sherpa-onnx-streaming-zipformer-en-20M-2023-02-17.tar.bz2"
)
MODEL_DIR_NAME = "sherpa-onnx-streaming-zipformer-en-20M-2023-02-17"

_lock = threading.Lock()
_recognizer = None


class TranscribeError(RuntimeError):
    pass


def pcm_to_f32(payload: bytes) -> np.ndarray:
    usable = len(payload) - (len(payload) % 4)
    if usable <= 0:
        return np.zeros(0, dtype=np.float32)
    return np.frombuffer(payload[:usable], dtype=np.float32).copy()


class ZipformerSession:
    """One microphone session. `committed` is finished phrases; `partial` is the live tail."""

    def __init__(self, recognizer) -> None:
        self._recognizer = recognizer
        with _lock:
            self._stream = recognizer.create_stream()
        self._committed: list[str] = []
        self._partial = ""

    def accept_pcm(self, payload: bytes) -> dict[str, str]:
        samples = pcm_to_f32(payload)
        if samples.size == 0:
            return self.view()
        with _lock:
            self._stream.accept_waveform(16000, samples)
            self._drain(final=False)
        return self.view()

    def finish(self) -> dict[str, str]:
        with _lock:
            self._stream.input_finished()
            self._drain(final=True)
        return self.view()

    def view(self) -> dict[str, str]:
        return {"committed": " ".join(self._committed).strip(), "partial": self._partial}

    def _drain(self, *, final: bool) -> None:
        while self._recognizer.is_ready(self._stream):
            self._recognizer.decode_stream(self._stream)
        text = str(self._recognizer.get_result(self._stream)).strip()
        if final or self._recognizer.is_endpoint(self._stream):
            if text:
                self._committed.append(text)
            self._partial = ""
            if not final:
                self._recognizer.reset(self._stream)
        else:
            self._partial = text


def get_recognizer(model_root: Path):
    global _recognizer
    with _lock:
        if _recognizer is not None:
            return _recognizer
        folder = ensure_model(model_root)
        try:
            import sherpa_onnx
        except ImportError as exc:
            raise TranscribeError(
                "sherpa-onnx is not installed, so Zipformer streaming is unavailable."
            ) from exc
        log.info("Loading Zipformer ONNX from %s", folder)
        _recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=str(folder / "tokens.txt"),
            encoder=str(_prefer(folder, "encoder")),
            decoder=str(_prefer(folder, "decoder")),
            joiner=str(_prefer(folder, "joiner")),
            num_threads=2,
            sample_rate=16000,
            feature_dim=80,
            enable_endpoint_detection=True,
            rule1_min_trailing_silence=2.0,
            rule2_min_trailing_silence=0.8,
            rule3_min_utterance_length=20,
            decoding_method="greedy_search",
            provider="cpu",
        )
        return _recognizer


def ensure_model(model_root: Path) -> Path:
    folder = model_root / MODEL_DIR_NAME
    if (folder / "tokens.txt").exists() and _prefer(folder, "encoder"):
        return folder
    model_root.mkdir(parents=True, exist_ok=True)
    archive = model_root / "zipformer.tar.bz2"
    log.info("Downloading streaming Zipformer (about 120 MB) to %s", folder)
    urllib.request.urlretrieve(MODEL_URL, archive)
    with tarfile.open(archive, "r:bz2") as tar:
        tar.extractall(model_root)
    archive.unlink(missing_ok=True)
    if not (folder / "tokens.txt").exists():
        raise TranscribeError("Zipformer download finished, but tokens.txt was not in the archive.")
    return folder


def _prefer(folder: Path, kind: str) -> Path:
    int8 = list(folder.glob(f"{kind}-*.int8.onnx"))
    plain = [path for path in folder.glob(f"{kind}-*.onnx") if "int8" not in path.name]
    chosen = (int8 or plain)
    if not chosen:
        raise TranscribeError(f"Zipformer archive has no {kind} ONNX file.")
    return chosen[0]
