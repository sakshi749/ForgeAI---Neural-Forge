"""Versioned prompt loading and bounded structured-model response parsing."""

import json
from json import JSONDecodeError
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from app.schemas.blueprint import ModelCallRecord

T = TypeVar("T", bound=BaseModel)
PROMPT_VERSION = "v1"
_PROMPT_ROOT = Path(__file__).resolve().parents[2] / "prompts" / PROMPT_VERSION


class StructuredResponseError(RuntimeError):
    """Raised when a model cannot return the requested validated JSON shape."""


class ModelInvocationError(RuntimeError):
    """Raised when the configured model client is unavailable or fails."""


def load_prompt(name: str) -> str:
    """Load a checked-in, versioned prompt."""

    if Path(name).name != name or not name.endswith(".md"):
        raise ValueError(f"Invalid prompt name: {name}")
    path = _PROMPT_ROOT / name
    if not path.is_file():
        raise FileNotFoundError(f"Prompt file not found: {path}")
    return path.read_text(encoding="utf-8")


def _json_object(response: str) -> object:
    text = response.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[-1].strip() == "```":
            text = "\n".join(lines[1:-1]).strip()
    try:
        return json.loads(text)
    except JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            raise
        return json.loads(text[start : end + 1])


def request_structured(
    client,
    *,
    operation: str,
    prompt_name: str,
    payload: dict[str, object],
    response_model: type[T],
    call_log: list[ModelCallRecord],
    max_attempts: int = 2,
    system_prompt_override: str | None = None,
) -> T:
    """Invoke the model with bounded JSON/schema repair attempts and a full call log."""

    if max_attempts < 1:
        raise ValueError("max_attempts must be at least one.")
    system_prompt = system_prompt_override or load_prompt(prompt_name)
    model_name = str(getattr(client, "model_name", "unknown"))
    prompt_version = f"{PROMPT_VERSION}/{prompt_name}"
    repair_feedback: str | None = None
    last_error = "No response received."
    for attempt in range(1, max_attempts + 1):
        request_payload = dict(payload)
        if repair_feedback is not None:
            request_payload["repair_feedback"] = repair_feedback
        prompt = json.dumps(request_payload, ensure_ascii=False, indent=2)
        try:
            response = client.invoke(prompt, system=system_prompt)
        except (OSError, RuntimeError, TimeoutError) as exc:
            call_log.append(
                ModelCallRecord(
                    operation=operation,
                    attempt=attempt,
                    model=model_name,
                    prompt_version=prompt_version,
                    success=False,
                    error=f"{type(exc).__name__}: {exc}",
                )
            )
            raise ModelInvocationError(
                f"Model invocation failed during {operation}: {exc}"
            ) from exc
        try:
            parsed = _json_object(response)
            result = response_model.model_validate(parsed)
        except (JSONDecodeError, ValidationError, TypeError, ValueError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            call_log.append(
                ModelCallRecord(
                    operation=operation,
                    attempt=attempt,
                    model=model_name,
                    prompt_version=prompt_version,
                    success=False,
                    response=response,
                    error=last_error,
                )
            )
            repair_feedback = (
                f"Your previous response failed validation: {last_error}. "
                "Return a corrected JSON object matching the requested schema exactly."
            )
            continue
        call_log.append(
            ModelCallRecord(
                operation=operation,
                attempt=attempt,
                model=model_name,
                prompt_version=prompt_version,
                success=True,
                response=response,
            )
        )
        return result
    raise StructuredResponseError(
        f"Model failed to produce valid {response_model.__name__} for {operation} "
        f"after {max_attempts} attempts: {last_error}"
    )
