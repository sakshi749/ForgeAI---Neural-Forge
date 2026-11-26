"""Tests for the tool registry interface."""

from typing import Any

import pytest

from app.tools import Tool, ToolRegistry, build_registry


class EchoTool(Tool):
    name = "echo"
    description = "Repeat the text argument. Used only in tests."

    def input_schema(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        }

    def run(self, arguments: dict[str, Any]) -> str:
        return str(arguments["text"])


def test_registry_starts_empty() -> None:
    registry = build_registry()
    assert len(registry) == 0
    assert registry.names() == []
    assert registry.list_specs() == []


def test_register_get_and_run() -> None:
    registry = ToolRegistry()
    registry.register(EchoTool())
    tool = registry.get("echo")
    assert tool.run({"text": "hello"}) == "hello"
    specs = registry.list_specs()
    assert specs[0].name == "echo"
    assert specs[0].input_schema["required"] == ["text"]


def test_duplicate_name_is_rejected() -> None:
    registry = ToolRegistry()
    registry.register(EchoTool())
    with pytest.raises(ValueError, match="already registered"):
        registry.register(EchoTool())


def test_missing_tool_names_what_exists() -> None:
    registry = ToolRegistry()
    registry.register(EchoTool())
    with pytest.raises(KeyError, match="echo"):
        registry.get("missing")


def test_unregister() -> None:
    registry = ToolRegistry()
    registry.register(EchoTool())
    registry.unregister("echo")
    assert registry.names() == []
