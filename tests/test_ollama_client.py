"""Tests for the Ollama client. These tests do not contact a real server."""

import json
from urllib import error

import pytest

from app.config import Settings
from app.llm.ollama_client import (
    OllamaConnectionError,
    OllamaModelClient,
    fetch_installed_models,
    message_text,
)


class _FakeResponse:
    def __init__(self, content: object) -> None:
        self.content = content


class _FakeChat:
    def __init__(self) -> None:
        self.messages: list[tuple[str, str]] | None = None

    def invoke(self, messages: list[tuple[str, str]]) -> _FakeResponse:
        self.messages = messages
        return _FakeResponse("agent definition")


def test_client_passes_settings_to_chat_ollama(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    class _CapturingChat:
        def __init__(self, **kwargs: object) -> None:
            captured.update(kwargs)

        def invoke(self, messages: list[tuple[str, str]]) -> _FakeResponse:
            return _FakeResponse("ok")

    monkeypatch.setattr("app.llm.ollama_client.ChatOllama", _CapturingChat)
    settings = Settings(
        _env_file=None,
        model_name="qwen2.5:3b",
        temperature=0.0,
        ollama_base_url="http://127.0.0.1:11434",
        request_timeout_seconds=30,
    )
    client = OllamaModelClient(settings, num_predict=512)
    assert client.invoke("Hello") == "ok"
    assert captured["model"] == "qwen2.5:3b"
    assert captured["base_url"] == "http://127.0.0.1:11434"
    assert captured["temperature"] == 0.0
    assert captured["client_kwargs"] == {"timeout": 30}
    assert captured["num_predict"] == 512


def test_invoke_includes_optional_system_message() -> None:
    chat = _FakeChat()
    client = OllamaModelClient(Settings(_env_file=None), chat_model=chat)
    text = client.invoke("Draft a checklist.", system="Follow the user request.")
    assert text == "agent definition"
    assert chat.messages == [
        ("system", "Follow the user request."),
        ("human", "Draft a checklist."),
    ]


def test_empty_prompt_is_rejected() -> None:
    client = OllamaModelClient(Settings(_env_file=None), chat_model=_FakeChat())
    with pytest.raises(ValueError, match="empty"):
        client.invoke("   ")


def test_message_text_joins_blocks() -> None:
    message = _FakeResponse([{"text": "Hello"}, " world"])
    assert message_text(message) == "Hello world"


def test_fetch_installed_models(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = json.dumps({"models": [{"name": "qwen2.5:3b"}, {"name": "llama3.2:1b"}]}).encode()

    class _Response:
        def read(self) -> bytes:
            return payload

        def __enter__(self) -> "_Response":
            return self

        def __exit__(self, *args: object) -> None:
            return None

    monkeypatch.setattr("app.llm.ollama_client.request.urlopen", lambda *args, **kwargs: _Response())
    names = fetch_installed_models("http://127.0.0.1:11434")
    assert names == ["qwen2.5:3b", "llama3.2:1b"]


def test_fetch_reports_connection_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fail(*args: object, **kwargs: object) -> None:
        raise error.URLError("connection refused")

    monkeypatch.setattr("app.llm.ollama_client.request.urlopen", _fail)
    with pytest.raises(OllamaConnectionError, match="Could not reach Ollama"):
        fetch_installed_models("http://127.0.0.1:11434")
