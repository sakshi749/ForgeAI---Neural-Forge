"""A concrete agent definition produced from a requirement.

The definition names the model, prompt, and tools. It does not run the agent
and it does not claim an evaluation result.
"""

from datetime import datetime
from enum import Enum

from pydantic import Field

from app.schemas.common import ForgeModel, new_id, utc_now


class AgentStatus(str, Enum):
    """Lifecycle of a saved agent definition."""

    DRAFT = "draft"
    READY = "ready"
    RETIRED = "retired"


class WorkflowStep(ForgeModel):
    """One step the agent is expected to follow."""

    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    tool_name: str | None = None


class AgentDefinition(ForgeModel):
    """The build recipe for one agent version.

    ``model`` records which model this version was written for. Callers should
    pass the name from configuration (``Settings.model_name``) rather than
    hardcoding it here.
    """

    id: str = Field(default_factory=lambda: new_id("agent"))
    name: str = Field(min_length=1)
    requirement_id: str = Field(min_length=1)
    version: int = Field(default=1, ge=1)
    role: str = Field(min_length=1)
    system_prompt: str = Field(min_length=1)
    model: str = Field(min_length=1)
    tool_names: list[str] = Field(default_factory=list)
    workflow: list[WorkflowStep] = Field(default_factory=list)
    knowledge_sources: list[str] = Field(default_factory=list)
    status: AgentStatus = AgentStatus.DRAFT
    created_at: datetime = Field(default_factory=utc_now)
