"""Tests for the shared Pydantic schemas."""

import pytest
from pydantic import ValidationError

from app.schemas import (
    AgentDefinition,
    AgentRequirement,
    EvaluationCase,
    EvaluationResult,
    GroundabilityReport,
    GroundabilityStatus,
    OptimizationRecord,
    WorkflowStep,
)


def test_requirement_strips_text_and_starts_unchecked() -> None:
    requirement = AgentRequirement(
        title="  Notes agent  ",
        raw_request="  Answer from notes.  ",
    )
    assert requirement.title == "Notes agent"
    assert requirement.raw_request == "Answer from notes."
    assert requirement.id.startswith("req_")
    report = GroundabilityReport(requirement_id=requirement.id)
    assert report.status is GroundabilityStatus.UNKNOWN
    assert report.findings == []
    assert report.assessed_at is None


def test_blank_title_is_rejected() -> None:
    with pytest.raises(ValidationError):
        AgentRequirement(title="  ", raw_request="Do something useful.")


def test_unknown_field_is_rejected() -> None:
    with pytest.raises(ValidationError):
        AgentRequirement(
            title="Notes agent",
            raw_request="Answer from notes.",
            department="hr",
        )


def test_evaluation_result_does_not_invent_a_judgment() -> None:
    case = EvaluationCase(
        name="Missing fact",
        input_text="What is the refund window?",
        expected_behavior="State that the supplied notes do not say.",
    )
    result = EvaluationResult(
        case_id=case.id,
        agent_id="agent_example",
        agent_version=1,
        model="qwen2.5:3b",
        output_text="The notes do not include a refund window.",
    )
    assert result.passed is None
    assert result.score is None
    assert result.executed_at is None


def test_score_must_be_between_zero_and_one() -> None:
    with pytest.raises(ValidationError):
        EvaluationResult(
            case_id="case_example",
            agent_id="agent_example",
            agent_version=1,
            model="qwen2.5:3b",
            score=1.5,
        )


def test_agent_and_optimization_records_round_trip_through_json() -> None:
    agent = AgentDefinition(
        name="Notes agent",
        requirement_id="req_example",
        role="Answer from supplied notes",
        system_prompt="Use only the provided notes.",
        model="qwen2.5:3b",
        workflow=[
            WorkflowStep(name="read", description="Read the notes."),
        ],
    )
    record = OptimizationRecord(
        agent_id=agent.id,
        from_version=agent.version,
        summary="No change has been applied yet.",
    )
    restored_agent = AgentDefinition.model_validate(agent.model_dump(mode="json"))
    restored_record = OptimizationRecord.model_validate(record.model_dump(mode="json"))
    assert restored_agent.name == "Notes agent"
    assert restored_record.status.value == "proposed"
    assert restored_record.evaluation_result_ids == []
