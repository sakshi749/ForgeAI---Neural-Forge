"""Evaluation cases and the results of actually running them.

A case describes an input and the behavior a reviewer expects. A result stores
what the agent produced. ``passed`` and ``score`` stay empty until a real run
and a real judgment fill them in. This package never fabricates either value.
"""

from datetime import datetime

from pydantic import Field

from app.schemas.common import ForgeModel, new_id, utc_now


class EvaluationCase(ForgeModel):
    """One input the agent should be tried against.

    ``expected_behavior`` is a written description, not a score.
    """

    id: str = Field(default_factory=lambda: new_id("case"))
    name: str = Field(min_length=1)
    input_text: str = Field(min_length=1)
    expected_behavior: str = Field(min_length=1)
    requirement_id: str | None = None
    agent_id: str | None = None
    context_notes: str = ""
    tags: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)


class EvaluationResult(ForgeModel):
    """What happened when an agent was run on one case.

    Create this only after a run. Leave ``passed`` and ``score`` as ``None``
    when nobody has judged the output yet.
    """

    id: str = Field(default_factory=lambda: new_id("result"))
    case_id: str = Field(min_length=1)
    agent_id: str = Field(min_length=1)
    agent_version: int = Field(ge=1)
    model: str = Field(min_length=1)
    output_text: str = ""
    observations: list[str] = Field(default_factory=list)
    passed: bool | None = None
    score: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Set only by a real evaluation. Never invent this value.",
    )
    error: str | None = None
    executed_at: datetime | None = None
    created_at: datetime = Field(default_factory=utc_now)
