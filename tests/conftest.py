import json
import re
from pathlib import Path

import pytest
from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

from app.llm import OllamaClient

_LINE = re.compile(r"^\[(\d+)\] (.*)$", re.MULTILINE)


class ScriptedModel:
    """Test double for the Ollama client: quotes every numbered line containing one of `cite` as a claim."""

    model = "scripted"

    def __init__(self, cite=(), reply=None):
        self.cite = [word.lower() for word in cite]
        self.reply = reply
        self.prompts = []

    def chat_json(self, system, user, schema):
        self.prompts.append(user)
        if self.reply is not None:
            return self.reply
        claims = [
            {"line": int(number), "text": json.loads(text[text.index(': "') + 2 :])}
            for number, text in _LINE.findall(user)
            if any(word in text.lower() for word in self.cite)
        ]
        return {"claims": claims, "grounded": bool(claims)}

    def status(self):
        return {"reachable": True, "model": self.model, "model_ready": True}


@pytest.fixture(scope="session", autouse=True)
def shared_embedding_model():
    # MeetingStore reuses this cache; without it every tmp data dir downloads ~80 MB.
    cache = Path.home() / ".cache" / "chroma" / "onnx_models" / "all-MiniLM-L6-v2"
    if not (cache / "onnx" / "model.onnx").exists():
        ONNXMiniLM_L6_V2.DOWNLOAD_PATH = cache
        ONNXMiniLM_L6_V2()(["warm up"])


@pytest.fixture(scope="session")
def scripted():
    return ScriptedModel


@pytest.fixture(scope="session")
def ollama():
    client = OllamaClient()
    status = client.status()
    if not status["reachable"]:
        pytest.skip("Ollama is not running")
    if not status["model_ready"]:
        pytest.skip(f"Ollama model {client.model} is not pulled")
    return client
