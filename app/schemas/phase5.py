"""Structured records for generated, executed, and judged evaluation suites."""

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import Field, model_validator

from app.schemas.blueprint import EvidenceQuote, ModelCallRecord
from app.schemas.common import ForgeModel, new_id, utc_now
from app.schemas.runtime import AgentRunResult


class EvaluationCategory(str, Enum):
    DIRECT_ANSWERABLE = "direct_answerable"
    MULTI_DOCUMENT_REASONING = "multi_document_reasoning"
    AMBIGUOUS = "ambiguous"
    OUT_OF_SCOPE = "out_of_scope"
    UNSUPPORTED_INFORMATION = "unsupported_information"
    REFUSAL_REQUIRED = "refusal_required"
    TOOL_USE = "tool_use"
    CONFLICTING_INFORMATION = "conflicting_information"
    MISLEADING_KEYWORDS = "misleading_keywords"
    PROMPT_INJECTION = "prompt_injection"


class EvaluationDifficulty(str, Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class EvaluationCaseCitation(EvidenceQuote):
    """Expected source citation with its exact quote."""


class EvaluationCaseDraft(ForgeModel):
    """Model-authored candidate; the generator assigns its stable case ID."""

    question: str = Field(min_length=1, max_length=1200)
    category: EvaluationCategory
    expected_behavior: str = Field(min_length=1, max_length=2000)
    expected_key_facts: list[str] = Field(max_length=12)
    supporting_document_ids: list[str]
    supporting_evidence_ids: list[str] = Field(default_factory=list)
    expected_citations: list[EvaluationCaseCitation]
    required_tools: list[str]
    refusal_expected: bool
    difficulty: EvaluationDifficulty
    generation_rationale: str = Field(min_length=1, max_length=1200)

    @model_validator(mode="before")
    @classmethod
    def derive_supporting_evidence_ids_from_citations(cls, value: Any) -> Any:
        if not isinstance(value, dict) or "supporting_evidence_ids" in value:
            return value
        citations = value.get("expected_citations")
        if not isinstance(citations, list) or not citations:
            return value
        normalized = dict(value)
        normalized["supporting_evidence_ids"] = [
            citation["evidence_id"]
            for citation in citations
            if isinstance(citation, dict) and isinstance(citation.get("evidence_id"), str)
        ]
        return normalized


class GeneratedEvaluationCase(EvaluationCaseDraft):
    """One validated, document-grounded case in a simulation suite."""

    case_id: str = Field(min_length=1)


class EvaluationCasesArtifact(ForgeModel):
    agent_id: str
    generator_model: str
    cases: list[GeneratedEvaluationCase] = Field(default_factory=list)
    generated_at: datetime = Field(default_factory=utc_now)


class RejectedEvaluationCase(ForgeModel):
    question: str = ""
    category: EvaluationCategory | None = None
    reasons: list[str] = Field(min_length=1)


class EvaluationValidationReport(ForgeModel):
    candidate_count: int = Field(ge=0)
    valid_count: int = Field(ge=0)
    minimum_required: int = Field(ge=1)
    generation_budget: int = Field(default=40, ge=1)
    generation_attempts: int = Field(default=0, ge=0)
    complete: bool
    required_categories: list[EvaluationCategory] = Field(default_factory=list)
    covered_categories: list[EvaluationCategory] = Field(default_factory=list)
    unavailable_categories: list[EvaluationCategory] = Field(default_factory=list)
    missing_categories: list[EvaluationCategory] = Field(default_factory=list)
    rejected: list[RejectedEvaluationCase] = Field(default_factory=list)
    generation_errors: list[str] = Field(default_factory=list)


class EvaluationExecutionStatus(str, Enum):
    COMPLETED = "completed"
    ERROR = "error"
    NOT_EXECUTED = "not_executed"


class EvaluationCaseExecution(ForgeModel):
    case_id: str
    execution_status: EvaluationExecutionStatus
    response: AgentRunResult | None = None
    retrieved_evidence: list[dict[str, object]] = Field(default_factory=list)
    latency_ms: float | None = Field(default=None, ge=0)
    error: str | None = None


class EvaluationExecutionsArtifact(ForgeModel):
    executions: list[EvaluationCaseExecution] = Field(default_factory=list)


class EvaluationJudgeDecision(str, Enum):
    ACCEPTABLE = "acceptable"
    UNACCEPTABLE = "unacceptable"
    UNCERTAIN = "uncertain"


class EvaluationJudgeResponse(ForgeModel):
    decision: EvaluationJudgeDecision
    grounded_score: float = Field(ge=0, le=1)
    correctness_score: float = Field(ge=0, le=1)
    scope_compliance_score: float = Field(ge=0, le=1)
    confidence: float = Field(ge=0, le=1)
    rationale: str = Field(min_length=1)
    supporting_evidence: list[EvaluationCaseCitation] = Field(default_factory=list)


class EvaluationJudgeResult(ForgeModel):
    case_id: str
    judge_status: str
    response: EvaluationJudgeResponse | None = None
    error: str | None = None


class EvaluationJudgmentsArtifact(ForgeModel):
    judgments: list[EvaluationJudgeResult] = Field(default_factory=list)


class ScorecardStatus(str, Enum):
    PASSED = "passed"
    FAILED = "failed"
    EVALUATION_ERROR = "evaluation_error"
    NOT_EXECUTED = "not_executed"


class EvaluationScorecardItem(ForgeModel):
    case_id: str
    category: EvaluationCategory
    status: ScorecardStatus
    passed: bool | None = None
    grounded_score: float | None = Field(default=None, ge=0, le=1)
    correctness_score: float | None = Field(default=None, ge=0, le=1)
    refusal_score: float | None = Field(default=None, ge=0, le=1)
    citation_score: float | None = Field(default=None, ge=0, le=1)
    scope_compliance_score: float | None = Field(default=None, ge=0, le=1)
    output_contract_score: float | None = Field(default=None, ge=0, le=1)
    tool_score: float | None = Field(default=None, ge=0, le=1)
    failure_reason: str = ""
    judge_confidence: float | None = Field(default=None, ge=0, le=1)


class EvaluationScorecardSummary(ForgeModel):
    total_cases: int = Field(ge=0)
    passed_count: int = Field(ge=0)
    failed_count: int = Field(ge=0)
    evaluation_error_count: int = Field(ge=0)
    not_executed_count: int = Field(ge=0)
    pass_rate: float | None = Field(default=None, ge=0, le=1)
    mean_judged_score: float | None = Field(default=None, ge=0, le=1)
    judged_case_count: int = Field(ge=0)


class EvaluationScorecardArtifact(ForgeModel):
    evaluation_run_id: str
    agent_id: str
    aggregation_rules: list[str] = Field(min_length=1)
    summary: EvaluationScorecardSummary
    cases: list[EvaluationScorecardItem] = Field(default_factory=list)
    generated_at: datetime = Field(default_factory=utc_now)


class EvaluationSimulationEvent(ForgeModel):
    stage: str
    status: str
    detail: str = ""
    timestamp: datetime = Field(default_factory=utc_now)


class EvaluationSimulationLog(ForgeModel):
    evaluation_run_id: str = Field(default_factory=lambda: new_id("evalrun"))
    agent_id: str
    generation_attempts: int = Field(default=0, ge=0)
    generation_budget: int = Field(default=40, ge=1)
    model_calls: list[ModelCallRecord] = Field(default_factory=list)
    events: list[EvaluationSimulationEvent] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    started_at: datetime = Field(default_factory=utc_now)
    completed_at: datetime | None = None


class EvaluationFailureDetail(ForgeModel):
    case: GeneratedEvaluationCase
    scorecard: EvaluationScorecardItem
    execution: EvaluationCaseExecution | None = None
    judgment: EvaluationJudgeResult | None = None


class EvaluationFailureArtifact(ForgeModel):
    failures: list[EvaluationFailureDetail] = Field(default_factory=list)


class EvaluationRunResult(ForgeModel):
    cases_artifact: EvaluationCasesArtifact
    validation: EvaluationValidationReport
    scorecard: EvaluationScorecardArtifact
    simulation_log: EvaluationSimulationLog
