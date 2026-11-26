"""Groundability, blueprint, and deterministic validation records."""

from datetime import datetime
from enum import Enum
import hashlib
from typing import Any, Literal

from pydantic import Field, model_validator

from app.schemas.common import ForgeModel, new_id, utc_now


class CapabilitySupportStatus(str, Enum):
    SUPPORTED = "SUPPORTED"
    PARTIALLY_SUPPORTED = "PARTIALLY_SUPPORTED"
    UNSUPPORTED = "UNSUPPORTED"
    UNCERTAIN = "UNCERTAIN"


class EvidenceQuote(ForgeModel):
    evidence_id: str = Field(min_length=1)
    quote: str = Field(min_length=1)


class VerificationJudgment(ForgeModel):
    stage: Literal["initial", "adjudication", "deterministic"]
    support_status: CapabilitySupportStatus
    rationale: str
    supporting_evidence: list[EvidenceQuote] = Field(default_factory=list)


class CapabilityAssessment(ForgeModel):
    capability_id: str = Field(min_length=1)
    requested_capability: str = Field(min_length=1)
    support_status: CapabilitySupportStatus
    supporting_evidence_ids: list[str] = Field(default_factory=list)
    supporting_document_ids: list[str] = Field(default_factory=list)
    supporting_tool_names: list[str] = Field(default_factory=list)
    candidate_evidence_ids: list[str] = Field(default_factory=list)
    explicit_fact_candidates: list[EvidenceQuote] = Field(default_factory=list)
    coverage_explanation: str = ""
    identified_gap: str = ""
    required_agent_behavior: str = Field(min_length=1)
    verification_error: str | None = None
    review_required: bool = False
    verification_judgments: list[VerificationJudgment] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def assign_deterministic_capability_id(cls, values: Any) -> Any:
        if isinstance(values, dict) and not values.get("capability_id"):
            capability = values.get("requested_capability")
            if isinstance(capability, str) and capability.strip():
                digest = hashlib.sha256(
                    capability.strip().casefold().encode("utf-8")
                ).hexdigest()[:16]
                values["capability_id"] = f"cap_{digest}"
        return values


class GroundabilityMatrix(ForgeModel):
    id: str = Field(default_factory=lambda: new_id("matrix"))
    requirement_id: str = Field(min_length=1)
    assessments: list[CapabilityAssessment] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)


class ToolSelection(ForgeModel):
    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    rationale: str = Field(min_length=1)
    execution_status: Literal["executable", "declared_only"]


class SourceManifestEntry(ForgeModel):
    document_id: str = Field(min_length=1)
    document_hash: str = Field(min_length=1)
    filename: str = Field(min_length=1)
    evidence_ids: list[str] = Field(default_factory=list)


class RetrievalConfiguration(ForgeModel):
    top_k: int = Field(ge=1)
    rrf_k: int = Field(ge=1)
    semantic_weight: float = Field(gt=0)
    bm25_weight: float = Field(gt=0)
    chunk_size: int = Field(ge=1)
    chunk_overlap: int = Field(ge=0)


class EmbeddingConfiguration(ForgeModel):
    model_name: str = Field(min_length=1)
    dimension: int | None = Field(default=None, ge=1)
    normalized: bool = True


class OutputContract(ForgeModel):
    format: Literal["markdown", "json", "plain_text"]
    required_fields: list[str] = Field(min_length=1)
    instructions: str = Field(min_length=1)


class GenerationParameters(ForgeModel):
    model: str = Field(min_length=1)
    temperature: float = Field(ge=0, le=2)
    prompt_version: str = Field(min_length=1)
    validation_attempts: int = Field(ge=1)


class AgentBlueprint(ForgeModel):
    agent_id: str = Field(default_factory=lambda: new_id("agent"))
    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    role: str = Field(min_length=1)
    system_prompt: str = Field(min_length=1)
    audience: str = Field(min_length=1)
    scope: str = Field(min_length=1)
    supported_topics: list[str] = Field(default_factory=list)
    must_refuse_topics: list[str] = Field(min_length=1)
    unsupported_capabilities: list[str] = Field(default_factory=list)
    grounding_policy: str = Field(min_length=1)
    retrieval_configuration: RetrievalConfiguration
    embedding_configuration: EmbeddingConfiguration
    tool_selection: list[ToolSelection] = Field(default_factory=list)
    output_contract: OutputContract
    citation_requirements: list[str] = Field(min_length=1)
    generation_parameters: GenerationParameters
    safety_guardrails: list[str] = Field(min_length=1)
    source_manifest: list[SourceManifestEntry] = Field(default_factory=list)
    version: int = Field(default=1, ge=1)


class BlueprintDraft(ForgeModel):
    """The model-selected output format; contract policy remains deterministic."""

    output_format: Literal["markdown", "json", "plain_text"]


class ValidationIssue(ForgeModel):
    code: str = Field(min_length=1)
    message: str = Field(min_length=1)
    severity: Literal["error", "warning"] = "error"


class BlueprintValidation(ForgeModel):
    passed: bool
    attempts: int = Field(ge=0)
    issues: list[ValidationIssue] = Field(default_factory=list)
    validated_at: datetime = Field(default_factory=utc_now)


class ModelCallRecord(ForgeModel):
    operation: str
    attempt: int = Field(ge=1)
    model: str
    prompt_version: str
    success: bool
    response: str = ""
    error: str | None = None


class WorkflowEvent(ForgeModel):
    stage: str
    status: Literal["started", "completed", "failed", "skipped"]
    detail: str = ""
    timestamp: datetime = Field(default_factory=utc_now)


class GenerationLog(ForgeModel):
    id: str = Field(default_factory=lambda: new_id("run"))
    requirement_id: str | None = None
    model: str
    prompt_versions: list[str] = Field(default_factory=list)
    model_calls: list[ModelCallRecord] = Field(default_factory=list)
    events: list[WorkflowEvent] = Field(default_factory=list)
