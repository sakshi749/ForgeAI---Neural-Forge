"""Reusable client for a local Ollama chat model.

The rest of ForgeAI should call ``OllamaModelClient`` instead of constructing
``ChatOllama`` itself. The model name, server URL, temperature, and timeout
come from ``Settings``, so they can be changed without editing this file.
"""

import json
from typing import Any
from urllib import error, request

from langchain_ollama import ChatOllama

from app.config import Settings, get_settings


class OllamaConnectionError(RuntimeError):
    """Raised when the Ollama HTTP API cannot be reached or returns invalid data."""


class OllamaModelClient:
    """Thin wrapper around LangChain's ``ChatOllama``.

    Pass ``chat_model`` only in tests that need to avoid a real model call.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        chat_model: Any | None = None,
        *,
        num_predict: int | None = None,
    ) -> None:
        self.settings = settings if settings is not None else get_settings()
        if num_predict is not None and num_predict < 1:
            raise ValueError("num_predict must be a positive integer.")
        if chat_model is not None:
            self._chat = chat_model
            return
        client_kwargs: dict[str, Any] = {"timeout": self.settings.request_timeout_seconds}
        self._chat = ChatOllama(
            model=self.settings.model_name,
            base_url=self.settings.ollama_base_url,
            temperature=self.settings.temperature,
            client_kwargs=client_kwargs,
            num_predict=num_predict,
            validate_model_on_init=False,
        )

    @property
    def model_name(self) -> str:
        return self.settings.model_name

    def invoke(self, prompt: str, *, system: str | None = None) -> str:
        """Send one prompt and return the assistant text.

        ``system`` is an optional system message. It is not tied to any
        particular job such as HR or procurement.
        """

        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")
        messages: list[tuple[str, str]] = []
        if system:
            messages.append(("system", system))
        messages.append(("human", prompt))
        response = self._chat.invoke(messages)
        return message_text(response)


def message_text(message: Any) -> str:
    """Pull plain text out of a LangChain message or a simple stand-in."""

    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and "text" in block:
                parts.append(str(block["text"]))
        return "".join(parts)
    return str(content)


def fetch_installed_models(base_url: str, timeout: float = 5.0) -> list[str]:
    """Ask a running Ollama server which models are installed.

    Uses the public ``GET /api/tags`` endpoint. This does not download a model
    and does not generate text.
    """

    endpoint = base_url.rstrip("/") + "/api/tags"
    http_request = request.Request(endpoint, method="GET")
    try:
        with request.urlopen(http_request, timeout=timeout) as response:
            raw = response.read().decode("utf-8")
    except error.URLError as exc:
        raise OllamaConnectionError(
            f"Could not reach Ollama at {base_url}. Is `ollama serve` running? ({exc.reason})"
        ) from exc
    except TimeoutError as exc:
        raise OllamaConnectionError(
            f"Timed out waiting for Ollama at {base_url}."
        ) from exc

    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise OllamaConnectionError("Ollama returned a response that was not JSON.") from exc

    models = payload.get("models", [])
    if not isinstance(models, list):
        raise OllamaConnectionError("Ollama /api/tags did not include a models list.")

    names: list[str] = []
    for item in models:
        if isinstance(item, dict) and isinstance(item.get("name"), str):
            names.append(item["name"])
    return names
