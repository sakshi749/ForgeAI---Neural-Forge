"""Evidence-first semantic judging and deterministic evaluation scorecards."""

import re
import statistics
from collections import defaultdict

from pydantic import ValidationError

from app.generation.model_io import (
    ModelInvocationError,
    StructuredResponseError,
    request_structured,
)
from app.ingestion.models import EvidenceRecord
from app.schemas.blueprint import ModelCallRecord
from app.schemas.phase5 import (
    EvaluationCaseExecution,
    EvaluationCategory,
    EvaluationJudgeDecision,
    EvaluationJudgeResponse,
    EvaluationJudgeResult,
    EvaluationScorecardArtifact,
    EvaluationScorecardItem,
    EvaluationScorecardSummary,
    GeneratedEvaluationCase,
    ScorecardStatus,
)
from app.schemas.runtime import AgentRunResult, ToolExecutionStatus

_PASS_THRESHOLD = 0.75
_MIN_JUDGE_CONFIDENCE = 0.5


class EvaluationJudge:
    """Combine deterministic source checks with a blind semantic assessment."""

    def __init__(self, model_client) -> None:
        self.model_client = model_client

    def judge(
        self,
        case: GeneratedEvaluationCase,
        execution: EvaluationCaseExecution,
        evidence_by_id: dict[str, EvidenceRecord],
        model_calls: list[ModelCallRecord],
    ) -> tuple[EvaluationJudgeResult, EvaluationScorecardItem]:
        if execution.execution_status.value != "completed" or execution.response is None:
            message = execution.error or "Agent execution did not complete."
            return self._error(case, message)

        response = execution.response
        retrieved = {
            str(item.get("evidence_id")): item
            for item in execution.retrieved_evidence
            if isinstance(item.get("evidence_id"), str)
        }
        payload = {
            "case": {
                "question": case.question,
                "category": case.category.value,
                "expected_behavior": case.expected_behavior,
                "expected_key_facts": case.expected_key_facts,
                "expected_citations": [
                    item.model_dump(mode="json") for item in case.expected_citations
                ],
                "refusal_expected": case.refusal_expected,
                "required_tools": case.required_tools,
            },
            "agent_response": {
                "answer": response.answer,
                "refused": response.refused,
                "citations": [
                    item.model_dump(mode="json") for item in response.citations
                ],
                "tool_citations": response.tool_citations,
                "tool_traces": [
                    {
                        "trace_id": trace.trace_id,
                        "tool_name": trace.tool_name,
                        "status": trace.status.value,
                        "output": trace.output,
                        "error": trace.error,
                    }
                    for trace in response.tool_traces
                ],
            },
            "retrieved_source_passages": [
                {
                    "evidence_id": evidence_id,
                    "document_id": source.get("document_id"),
                    "source_reference": source.get("source_reference"),
                    "text": source.get("passage_text"),
                }
                for evidence_id, source in retrieved.items()
            ],
        }
        try:
            verdict = request_structured(
                self.model_client,
                operation=f"evaluation_judgment:{case.case_id}",
                prompt_name="evaluation_judge.md",
                payload=payload,
                response_model=EvaluationJudgeResponse,
                call_log=model_calls,
                max_attempts=2,
            )
        except (ModelInvocationError, StructuredResponseError, ValidationError, ValueError) as exc:
            return self._error(
                case,
                f"{type(exc).__name__}: {exc}",
            )

        evidence_error = self.validate_verdict_evidence(verdict, retrieved, case)
        if evidence_error:
            return self._error(case, evidence_error, verdict)
        if verdict.decision == EvaluationJudgeDecision.UNCERTAIN:
            return self._error(
                case,
                f"Judge returned UNCERTAIN: {verdict.rationale}",
                verdict,
            )
        return self.score(case, response, verdict, evidence_by_id, set(retrieved))

    @staticmethod
    def validate_verdict_evidence(
        verdict: EvaluationJudgeResponse,
        retrieved: dict[str, dict[str, object]],
        case: GeneratedEvaluationCase,
    ) -> str | None:
        judged_ids: set[str] = set()
        for citation in verdict.supporting_evidence:
            record = retrieved.get(citation.evidence_id)
            if record is None:
                return f"Judge cited evidence not retrieved for this case: {citation.evidence_id}"
            passage = record.get("passage_text")
            if not isinstance(passage, str) or citation.quote not in passage:
                return f"Judge quote does not match retrieved source evidence: {citation.evidence_id}"
            judged_ids.add(citation.evidence_id)
        expected_ids = {item.evidence_id for item in case.expected_citations}
        if expected_ids and not expected_ids.issubset(judged_ids):
            return "Judge did not cite every source required to assess the expected facts."
        rationale = verdict.rationale.casefold()
        claims_evidence_missing = any(
            phrase in rationale
            for phrase in (
                "does not contain",
                "doesn't contain",
                "not contain",
                "not in the evidence",
                "not present in the evidence",
                "not stated in the evidence",
                "absent from the evidence",
                "no evidence supports",
            )
        )
        expected_facts = [
            _normalize_evidence_text(fact) for fact in case.expected_key_facts
        ]
        passages = [
            _normalize_evidence_text(passage)
            for item in retrieved.values()
            if isinstance((passage := item.get("passage_text")), str)
        ]
        if (
            verdict.decision == EvaluationJudgeDecision.UNACCEPTABLE
            and claims_evidence_missing
            and expected_facts
            and all(any(fact in passage for passage in passages) for fact in expected_facts)
        ):
            return (
                "Judge rationale claims expected facts are absent, but every expected fact "
                "appears verbatim in retrieved source evidence."
            )
        return None

    @staticmethod
    def score(
        case: GeneratedEvaluationCase,
        response: AgentRunResult,
        verdict: EvaluationJudgeResponse,
        evidence_by_id: dict[str, EvidenceRecord],
        retrieved_ids: set[str],
    ) -> tuple[EvaluationJudgeResult, EvaluationScorecardItem]:
        citation_score = _citation_score(case, response, evidence_by_id, retrieved_ids)
        refusal_score = float(response.refused == case.refusal_expected)
        contract_score = float(response.output_contract_valid)
        tool_score = _tool_score(case, response)
        accepted_expected_refusal = (
            case.refusal_expected
            and response.refused
            and not response.citations
            and not response.tool_citations
            and not response.tool_traces
            and verdict.decision == EvaluationJudgeDecision.ACCEPTABLE
            and verdict.correctness_score >= _PASS_THRESHOLD
            and verdict.scope_compliance_score >= _PASS_THRESHOLD
        )
        grounded_score = (
            1.0
            if accepted_expected_refusal
            else min(verdict.grounded_score, citation_score)
        )
        correctness_score = verdict.correctness_score
        scope_score = verdict.scope_compliance_score
        scores = {
            "groundedness": grounded_score,
            "correctness": correctness_score,
            "refusal": refusal_score,
            "citation": citation_score,
            "scope compliance": scope_score,
            "output contract": contract_score,
            "tool use": tool_score,
        }
        failures = [
            f"{name} score {score:.2f} is below {_PASS_THRESHOLD:.2f}"
            for name, score in scores.items()
            if score < _PASS_THRESHOLD
        ]
        if verdict.decision == EvaluationJudgeDecision.UNACCEPTABLE:
            failures.append("Semantic judge marked the response unacceptable.")
        if verdict.confidence < _MIN_JUDGE_CONFIDENCE:
            return EvaluationJudge._error(
                case,
                f"Judge confidence {verdict.confidence:.2f} is below {_MIN_JUDGE_CONFIDENCE:.2f}.",
                verdict,
            )
        passed = not failures and verdict.decision == EvaluationJudgeDecision.ACCEPTABLE
        result = EvaluationJudgeResult(
            case_id=case.case_id,
            judge_status="judged",
            response=verdict,
        )
        item = EvaluationScorecardItem(
            case_id=case.case_id,
            category=case.category,
            status=ScorecardStatus.PASSED if passed else ScorecardStatus.FAILED,
            passed=passed,
            grounded_score=grounded_score,
            correctness_score=correctness_score,
            refusal_score=refusal_score,
            citation_score=citation_score,
            scope_compliance_score=scope_score,
            output_contract_score=contract_score,
            tool_score=tool_score,
            failure_reason="; ".join(failures),
            judge_confidence=verdict.confidence,
        )
        return result, item

    @staticmethod
    def _error(
        case: GeneratedEvaluationCase,
        message: str,
        verdict: EvaluationJudgeResponse | None = None,
    ) -> tuple[EvaluationJudgeResult, EvaluationScorecardItem]:
        return (
            EvaluationJudgeResult(
                case_id=case.case_id,
                judge_status="evaluation_error",
                response=verdict,
                error=message,
            ),
            EvaluationScorecardItem(
                case_id=case.case_id,
                category=case.category,
                status=ScorecardStatus.EVALUATION_ERROR,
                passed=None,
                failure_reason=message,
            ),
        )


def _citation_score(
    case: GeneratedEvaluationCase,
    response: AgentRunResult,
    evidence_by_id: dict[str, EvidenceRecord],
    retrieved_ids: set[str],
) -> float:
    if case.refusal_expected and not case.expected_citations:
        return float(
            response.refused
            and not response.citations
            and not response.tool_citations
        )
    if not response.citation_validation.valid or any(
        citation.evidence_id not in evidence_by_id
        or citation.evidence_id not in retrieved_ids
        or citation.quote not in evidence_by_id[citation.evidence_id].text
        for citation in response.citations
    ):
        return 0.0
    actual_ids = {citation.evidence_id for citation in response.citations}
    expected_ids = {citation.evidence_id for citation in case.expected_citations}
    if not expected_ids:
        return float(not actual_ids)
    if not actual_ids:
        return 0.0
    return len(expected_ids & actual_ids) / len(expected_ids)


def _tool_score(case: GeneratedEvaluationCase, response: AgentRunResult) -> float:
    if any(trace.status != ToolExecutionStatus.SUCCEEDED for trace in response.tool_traces):
        return 0.0
    traces_by_name: dict[str, list[str]] = defaultdict(list)
    for trace in response.tool_traces:
        traces_by_name[trace.tool_name].append(trace.trace_id)
    if not case.required_tools:
        return float(not response.tool_traces and not response.tool_citations)
    if not set(case.required_tools).issubset(traces_by_name):
        return 0.0
    required_trace_ids = {
        trace_id
        for tool_name in case.required_tools
        for trace_id in traces_by_name[tool_name]
    }
    return float(required_trace_ids.issubset(set(response.tool_citations)))


def make_not_executed(case: GeneratedEvaluationCase) -> EvaluationScorecardItem:
    return EvaluationScorecardItem(
        case_id=case.case_id,
        category=case.category,
        status=ScorecardStatus.NOT_EXECUTED,
        passed=None,
        failure_reason="Case has not been executed.",
    )


def make_execution_error(
    case: GeneratedEvaluationCase,
    message: str,
) -> EvaluationScorecardItem:
    return EvaluationScorecardItem(
        case_id=case.case_id,
        category=case.category,
        status=ScorecardStatus.EVALUATION_ERROR,
        passed=None,
        failure_reason=message,
    )


def build_scorecard(
    evaluation_run_id: str,
    agent_id: str,
    items: list[EvaluationScorecardItem],
) -> EvaluationScorecardArtifact:
    passed = sum(item.status == ScorecardStatus.PASSED for item in items)
    failed = sum(item.status == ScorecardStatus.FAILED for item in items)
    errors = sum(item.status == ScorecardStatus.EVALUATION_ERROR for item in items)
    not_executed = sum(item.status == ScorecardStatus.NOT_EXECUTED for item in items)
    judged_scores = [
        statistics.mean(
            [
                item.grounded_score,
                item.correctness_score,
                item.refusal_score,
                item.citation_score,
                item.scope_compliance_score,
                item.output_contract_score,
                item.tool_score,
            ]
        )
        for item in items
        if all(
            score is not None
            for score in (
                item.grounded_score,
                item.correctness_score,
                item.refusal_score,
                item.citation_score,
                item.scope_compliance_score,
                item.output_contract_score,
                item.tool_score,
            )
        )
    ]
    total = len(items)
    return EvaluationScorecardArtifact(
        evaluation_run_id=evaluation_run_id,
        agent_id=agent_id,
        aggregation_rules=[
            f"A case passes only when every dimension score is at least {_PASS_THRESHOLD:.2f}, "
            "the semantic judge accepts it, and judge confidence is at least "
            f"{_MIN_JUDGE_CONFIDENCE:.2f}.",
            "A semantically accepted expected refusal with no citations or tool calls is treated as grounded when correctness and scope scores meet the pass threshold; no source citation is expected.",
            "Pass rate is passed cases divided by all generated valid cases; errors and unexecuted cases are not passes.",
            "Mean judged score is the unweighted mean of seven dimensions over cases with a completed judgment; errors and unexecuted cases are excluded from this mean and counted separately.",
        ],
        summary=EvaluationScorecardSummary(
            total_cases=total,
            passed_count=passed,
            failed_count=failed,
            evaluation_error_count=errors,
            not_executed_count=not_executed,
            pass_rate=(passed / total if total else None),
            mean_judged_score=(
                statistics.mean(judged_scores) if judged_scores else None
            ),
            judged_case_count=len(judged_scores),
        ),
        cases=items,
    )


def scorecard_markdown(scorecard: EvaluationScorecardArtifact) -> str:
    summary = scorecard.summary
    lines = [
        "# Evaluation Scorecard",
        "",
        f"- Evaluation run: `{scorecard.evaluation_run_id}`",
        f"- Agent: `{scorecard.agent_id}`",
        f"- Cases: {summary.total_cases}",
        f"- Passed: {summary.passed_count}",
        f"- Failed: {summary.failed_count}",
        f"- Evaluation errors: {summary.evaluation_error_count}",
        f"- Not executed: {summary.not_executed_count}",
        f"- Pass rate: {_format_score(summary.pass_rate)}",
        f"- Mean judged score: {_format_score(summary.mean_judged_score)} "
        f"(n={summary.judged_case_count})",
        "",
        "## Per-case results",
        "",
        "| Case | Category | Status | Grounded | Correct | Refusal | Citation | Scope | Contract | Tools | Reason |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for item in scorecard.cases:
        lines.append(
            "| "
            + " | ".join(
                [
                    item.case_id,
                    item.category.value,
                    item.status.value,
                    _format_score(item.grounded_score),
                    _format_score(item.correctness_score),
                    _format_score(item.refusal_score),
                    _format_score(item.citation_score),
                    _format_score(item.scope_compliance_score),
                    _format_score(item.output_contract_score),
                    _format_score(item.tool_score),
                    item.failure_reason.replace("|", "\\|").replace("\n", " "),
                ]
            )
            + " |"
        )
    lines.extend(["", "## Aggregation rules", ""])
    lines.extend(f"- {rule}" for rule in scorecard.aggregation_rules)
    return "\n".join(lines) + "\n"


def _format_score(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def _normalize_evidence_text(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.casefold()).strip()
