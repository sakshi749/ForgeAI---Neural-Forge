"""Interface every ForgeAI tool implements.

Tools are registered by name and described with a JSON schema so later phases
can hand that description to the model. Phase 1 does not ship domain tools.
"""

from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, Field

from app.schemas.common import ForgeModel


class ToolSpec(ForgeModel):
    """Description of a tool, safe to show to a model or save as an artifact."""

    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    input_schema: dict[str, Any] = Field(
        default_factory=lambda: {
            "type": "object",
            "properties": {},
            "additionalProperties": True,
        }
    )
    output_schema: dict[str, Any] = Field(
        default_factory=lambda: {"type": "string"}
    )


class Tool(ABC):
    """Base class for a callable tool.

    Subclasses set ``name`` and ``description``, and implement ``run``.
    """

    name: str
    description: str
    input_model: type[BaseModel] | None = None
    output_model: type[BaseModel] | None = None

    @property
    def spec(self) -> ToolSpec:
        return ToolSpec(
            name=self.name,
            description=self.description,
            input_schema=self.input_schema(),
            output_schema=(
                self.output_model.model_json_schema()
                if self.output_model is not None
                else {"type": "string"}
            ),
        )

    def input_schema(self) -> dict[str, Any]:
        """JSON schema for the arguments dictionary. Override when needed."""

        return {
            "type": "object",
            "properties": {},
            "additionalProperties": True,
        }

    @abstractmethod
    def run(self, arguments: dict[str, Any]) -> str:
        """Execute the tool and return a text result for the agent."""
