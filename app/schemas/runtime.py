"""Validated runtime responses, tool traces, and citation checks."""

from datetime import datetime
from enum import Enum

from pydantic import Field

from app.schemas.blueprint import CapabilityAssessment, CapabilitySupportStatus, EvidenceQuote
from app.schemas.common import ForgeModel, new_id, utc_now


class ToolExecutionStatus(str, Enum):
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    DENIED = "denied"
    TIMED_OUT = "timed_out"


class RuntimeCitation(EvidenceQuote):
    pass


class RuntimeToolCall(ForgeModel):
    tool_name: str = Field(min_length=1)
    arguments: dict[str, object]


class AgentDraftResponse(ForgeModel):
    answer: str = ""
    citations: list[RuntimeCitation] = Field(default_factory=list)
    tool_citations: list[str] = Field(default_factory=list)
    tool_calls: list[RuntimeToolCall] = Field(default_factory=list, max_length=4)
    refused: bool = False


class AnswerVerification(ForgeModel):
    support_status: CapabilitySupportStatus
    rationale: str
    supporting_evidence: list[EvidenceQuote] = Field(default_factory=list)
    supporting_tool_trace_ids: list[str] = Field(default_factory=list)


class ToolExecutionTrace(ForgeModel):
    trace_id: str = Field(default_factory=lambda: new_id("tooltrace"))
    tool_name: str
    status: ToolExecutionStatus
    arguments: dict[str, object] = Field(default_factory=dict)
    output: object | None = None
    source_references: list[dict[str, object]] = Field(default_factory=list)
    started_at: datetime = Field(default_factory=utc_now)
    completed_at: datetime | None = None
    duration_ms: float = Field(default=0, ge=0)
    timeout_seconds: float = Field(gt=0)
    error: str | None = None


class CitationValidation(ForgeModel):
    valid: bool
    checked_citations: int = Field(ge=0)
    issues: list[str] = Field(default_factory=list)


class RuntimeModelCall(ForgeModel):
    operation: str
    attempt: int = Field(ge=1)
    model: str
    success: bool
    response: str = ""
    error: str | None = None


class AgentRunResult(ForgeModel):
    run_id: str = Field(default_factory=lambda: new_id("execution"))
    agent_id: str
    agent_name: str
    query: str
    answer: str
    formatted_output: str
    support_status: CapabilitySupportStatus
    refused: bool
    citations: list[RuntimeCitation] = Field(default_factory=list)
    tool_citations: list[str] = Field(default_factory=list)
    tool_traces: list[ToolExecutionTrace] = Field(default_factory=list)
    citation_validation: CitationValidation
    output_contract_valid: bool
    validation_issues: list[str] = Field(default_factory=list)
    model_calls: list[RuntimeModelCall] = Field(default_factory=list)
    groundability_assessment: CapabilityAssessment | None = None
    executed_at: datetime = Field(default_factory=utc_now)


class ToolSelectionDecision(ForgeModel):
    allowed: bool
    tool_name: str
    rationale: str
    required_by_requirements: bool
    registered: bool
