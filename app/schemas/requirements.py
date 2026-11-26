"""What the user wants an agent to do, before any agent is built.

This record is domain-neutral. A recruiting agent and a procurement agent
are both just requirements with different text.
"""

from datetime import datetime

from pydantic import Field

from app.schemas.common import ForgeModel, new_id, utc_now


class AgentRequirement(ForgeModel):
    """A request to build an agent.

    ``raw_request`` keeps the original wording. The lists underneath are the
    structured view later phases will check for groundability.
    """

    id: str = Field(default_factory=lambda: new_id("req"))
    title: str = Field(min_length=1)
    raw_request: str = Field(min_length=1)
    goals: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    inputs: list[str] = Field(default_factory=list)
    outputs: list[str] = Field(default_factory=list)
    knowledge_sources: list[str] = Field(default_factory=list)
    requested_capabilities: list[str] = Field(default_factory=list)
    success_criteria: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)
