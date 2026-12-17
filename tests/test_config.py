import importlib

import app.config as config


def test_environment_variable_overrides_env_file(monkeypatch):
    monkeypatch.setenv("OLLAMA_MODEL", "qwen3:8b")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://ollama:11434/")
    try:
        reloaded = importlib.reload(config)
        assert reloaded.OLLAMA_MODEL == "qwen3:8b"
        assert reloaded.OLLAMA_BASE_URL == "http://ollama:11434"
    finally:
        monkeypatch.undo()
        importlib.reload(config)
