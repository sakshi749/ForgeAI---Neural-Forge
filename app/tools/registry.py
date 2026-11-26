"""In-memory registry of tools an agent is allowed to call.

The registry does not know what the tools do. Callers register concrete
``Tool`` subclasses. Looking up a missing name raises ``KeyError``.
"""

from app.tools.base import Tool, ToolSpec


class ToolRegistry:
    """Map of tool name to tool instance."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        """Add a tool. Raises ``ValueError`` if the name is blank or already used."""

        name = getattr(tool, "name", "")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Tool name is required.")
        if name in self._tools:
            raise ValueError(f"Tool '{name}' is already registered.")
        self._tools[name] = tool

    def unregister(self, name: str) -> None:
        """Remove a tool by name. Raises ``KeyError`` when it is missing."""

        if name not in self._tools:
            raise KeyError(self._missing_message(name))
        del self._tools[name]

    def get(self, name: str) -> Tool:
        """Return the tool registered under ``name``."""

        try:
            return self._tools[name]
        except KeyError as exc:
            raise KeyError(self._missing_message(name)) from exc

    def names(self) -> list[str]:
        """Sorted tool names currently registered."""

        return sorted(self._tools)

    def list_specs(self) -> list[ToolSpec]:
        """Descriptions of every registered tool, in name order."""

        return [self._tools[name].spec for name in self.names()]

    def __len__(self) -> int:
        return len(self._tools)

    def _missing_message(self, name: str) -> str:
        known = ", ".join(self.names()) or "(none)"
        return f"Tool '{name}' is not registered. Known tools: {known}."


def build_registry() -> ToolRegistry:
    """Return the registry later phases should add tools to.

    Phase 1 starts empty on purpose. Domain tools are registered by the phase
    that implements them, not by this foundation.
    """

    return ToolRegistry()
