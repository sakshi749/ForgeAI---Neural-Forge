"""Validated intake interview and structured agent requirements."""

from typing import Literal

from pydantic import ConfigDict, Field, field_validator

from app.schemas.common import ForgeModel, new_id

ClarificationField = Literal[
    "agent_name",
    "purpose",
    "audience",
    "scope",
    "tone",
    "must_answer_topics",
    "must_refuse_topics",
    "required_capabilities",
]


class IntakeDraft(ForgeModel):
    """Model-extracted fields before clarification and conservative defaults."""

    agent_name: str | None = None
    purpose: str | None = None
    audience: str | None = None
    scope: str | None = None
    tone: str | None = None
    must_answer_topics: list[str] | None = None
    must_refuse_topics: list[str] | None = None
    required_capabilities: list[str] | None = None


class ClarificationQuestion(ForgeModel):
    id: str = Field(default_factory=lambda: new_id("question"))
    field: ClarificationField
    question: str = Field(min_length=1)
    reason: str = Field(min_length=1)


class IntakePlan(ForgeModel):
    initial_requirements: IntakeDraft
    questions: list[ClarificationQuestion] = Field(default_factory=list, max_length=5)


class ClarificationRecord(ForgeModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=False)

    question_id: str
    field: ClarificationField
    question: str
    answer: str | None = None
    mode: Literal["interactive", "unattended"]
    status: Literal["answered", "defaulted", "resolved_from_sources"]
    reason: str


class RequirementExtraction(ForgeModel):
    """Complete structured interpretation returned after the interview."""

    agent_name: str | None = None
    purpose: str | None = None
    audience: str | None = None
    scope: str | None = None
    tone: str | None = None
    must_answer_topics: list[str] | None = None
    must_refuse_topics: list[str] | None = None
    required_capabilities: list[str] | None = None


class AgentRequirements(ForgeModel):
    """Traceable, validated requirements retained through blueprint generation."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=False)

    id: str = Field(default_factory=lambda: new_id("req"))
    original_brief: str = Field(min_length=1)
    agent_name: str = Field(min_length=1)
    purpose: str = Field(min_length=1)
    audience: str = Field(min_length=1)
    scope: str = Field(min_length=1)
    tone: str = Field(min_length=1)
    must_answer_topics: list[str] = Field(default_factory=list)
    must_refuse_topics: list[str] = Field(default_factory=list)
    required_capabilities: list[str] = Field(min_length=1)
    supported_capabilities: list[str] = Field(default_factory=list)
    unsupported_capabilities: list[str] = Field(default_factory=list)
    required_tools: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    clarification_history: list[ClarificationRecord] = Field(default_factory=list)
    source_document_ids: list[str] = Field(default_factory=list)

    @field_validator("original_brief")
    @classmethod
    def brief_must_contain_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("The original brief cannot be blank.")
        return value

    @field_validator("agent_name", "purpose", "audience", "scope", "tone")
    @classmethod
    def required_text_must_not_be_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Required requirement text cannot be blank.")
        return cleaned

    @field_validator(
        "must_answer_topics",
        "must_refuse_topics",
        "required_capabilities",
        "supported_capabilities",
        "unsupported_capabilities",
        "required_tools",
        "assumptions",
        "source_document_ids",
    )
    @classmethod
    def list_items_must_not_be_blank(cls, values: list[str]) -> list[str]:
        cleaned = [value.strip() for value in values if value.strip()]
        return list(dict.fromkeys(cleaned))
