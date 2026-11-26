"""Interactive and unattended requirements intake over briefs and extracted sources."""

import re
from collections.abc import Callable
from typing import Literal

from app.generation.model_io import request_structured
from app.ingestion.models import EvidenceRecord, IngestionResult
from app.schemas.blueprint import ModelCallRecord
from app.schemas.intake import (
    AgentRequirements,
    ClarificationQuestion,
    ClarificationRecord,
    IntakeDraft,
    IntakePlan,
    RequirementExtraction,
)

_CONSERVATIVE_DEFAULTS = {
    "agent_name": "Evidence Assistant",
    "purpose": "Respond only within source-supported scope using approved tools.",
    "audience": "The requester and the users they identify.",
    "scope": "Answer only the listed capabilities using verified source evidence or approved tools.",
    "tone": "Clear and neutral.",
    "must_answer_topics": [],
    "must_refuse_topics": [
        "Claims not directly supported by approved evidence or tool results.",
        "Requests outside the defined scope.",
    ],
    "required_capabilities": [
        "Answer questions only when supported by verified source evidence or an approved tool."
    ],
}
_GENERIC_REQUIREMENT_TERMS = {
    "a", "an", "and", "answer", "answers", "are", "as", "assistant", "agent",
    "based", "by", "claim", "claims", "do", "evidence", "fact", "facts", "for",
    "from", "guess", "guesses", "guessed", "in", "information", "into", "is",
    "it", "must", "not", "note", "notes", "of", "on", "only", "or", "present",
    "provid", "provide", "provided", "suppli", "supplied", "absent",
    "request", "requested", "retrieve", "say", "should", "source", "sources",
    "state", "support", "supported", "supplied", "that", "the", "their", "these",
    "this", "to", "use", "when", "with", "without",
}


def _topic_terms(value: str) -> set[str]:
    terms: set[str] = set()
    for token in re.findall(r"[a-z0-9]+", value.casefold()):
        if token.endswith("ies") and len(token) > 4:
            token = token[:-3] + "y"
        elif token.endswith("s") and len(token) > 4 and not token.endswith("ss"):
            token = token[:-1]
        if token.endswith("ing") and len(token) > 6:
            token = token[:-3]
        elif token.endswith("ed") and len(token) > 5:
            token = token[:-2]
        if token not in _GENERIC_REQUIREMENT_TERMS:
            terms.add(token)
    return terms


def _traceable_topic(value: str, requester_text: str, *, strict: bool = False) -> bool:
    # This rejects clearly unrequested topics; it does not establish evidence support.
    terms = _topic_terms(value)
    if not terms:
        return False
    overlap = terms & _topic_terms(requester_text)
    if not overlap:
        return False
    return not strict or len(overlap) / len(terms) >= 0.7


def _is_missing(value: str | list[str] | None) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    return not any(item.strip() for item in value)


def _is_requested_capability(value: str, requester_text: str) -> bool:
    lowered = value.casefold()
    if re.search(r"\b(create|build|develop|design|implement|generate)\b", lowered) and re.search(
        r"\b(agent|assistant|bot|system)\b", lowered
    ):
        return False
    if re.search(r"\b(if|when)\b", lowered) and re.search(
        r"\b(do not|don't|never|not)\b", lowered
    ):
        return False
    if re.search(r"\b(do not|don't|never)\b", lowered):
        return False
    return _traceable_topic(value, requester_text)


def _document_context(
    ingestion: IngestionResult,
    evidence: list[EvidenceRecord],
) -> dict[str, object]:
    return {
        "documents": [
            {
                "document_id": document.document_id,
                "filename": document.filename,
                "file_type": document.file_type,
                "document_hash": document.document_hash,
                "extraction_status": document.extraction_status,
                "extracted_excerpt": document.extracted_text[:2000],
                "warnings": [warning.model_dump(mode="json") for warning in document.warnings],
            }
            for document in ingestion.documents
        ],
        "retrieved_source_passages": [
            {
                "evidence_id": record.evidence_id,
                "document_id": record.document_id,
                "source_filename": record.source_filename,
                "page_number": record.page_number,
                "section": record.section,
                "csv_row": record.csv_row,
                "text": record.text[:1500],
            }
            for record in evidence[:12]
        ],
    }


def _merge_requirement_value(
    current: str | list[str] | None,
    answer: str | None,
    *,
    list_field: bool,
) -> str | list[str] | None:
    if answer is None or not answer.strip():
        return current
    if not list_field:
        return answer.strip()
    existing = current if isinstance(current, list) else []
    return list(dict.fromkeys([*existing, answer.strip()]))


class IntakeInterviewer:
    """Create a bounded, relevant clarification plan and validated requirements."""

    def __init__(self, model_client, *, max_model_attempts: int = 2) -> None:
        if max_model_attempts < 1:
            raise ValueError("max_model_attempts must be at least one.")
        self.model_client = model_client
        self.max_model_attempts = max_model_attempts

    def interview(
        self,
        brief: str,
        ingestion: IngestionResult,
        retrieved_evidence: list[EvidenceRecord],
        *,
        mode: Literal["interactive", "unattended"],
        call_log: list[ModelCallRecord],
        input_fn: Callable[[str], str] | None = None,
    ) -> AgentRequirements:
        """Inspect both inputs before asking at most five in-scope questions."""

        if mode not in {"interactive", "unattended"}:
            raise ValueError("mode must be 'interactive' or 'unattended'.")
        if not brief.strip():
            raise ValueError("The user brief cannot be blank.")
        context = _document_context(ingestion, retrieved_evidence)
        plan = request_structured(
            self.model_client,
            operation="intake_planning",
            prompt_name="intake_planning.md",
            payload={"original_brief": brief, **context},
            response_model=IntakePlan,
            call_log=call_log,
            max_attempts=self.max_model_attempts,
        )
        questions = self._relevant_questions(plan)
        answers: dict[str, str | None] = {}
        if mode == "interactive":
            ask = input_fn or input
            for question in questions:
                answers[question.id] = ask(
                    f"{question.question} (press Enter to use a safe default): "
                )
        else:
            answers = {question.id: None for question in questions}

        final_extraction = request_structured(
            self.model_client,
            operation="requirements_extraction",
            prompt_name="requirement_extraction.md",
            payload={
                "original_brief": brief,
                "clarification_answers": [
                    {
                        "field": question.field,
                        "question": question.question,
                        "answer": answers[question.id],
                    }
                    for question in questions
                ],
            },
            response_model=RequirementExtraction,
            call_log=call_log,
            max_attempts=self.max_model_attempts,
        )
        requirements = self._build_requirements(
            brief,
            plan,
            final_extraction,
            questions,
            answers,
            mode,
            ingestion,
        )
        return requirements

    @staticmethod
    def _relevant_questions(plan: IntakePlan) -> list[ClarificationQuestion]:
        missing_fields = {
            field_name
            for field_name in IntakeDraft.model_fields
            if _is_missing(getattr(plan.initial_requirements, field_name))
        }
        selected: list[ClarificationQuestion] = []
        seen_fields: set[str] = set()
        for question in plan.questions:
            if question.field in missing_fields and question.field not in seen_fields:
                selected.append(question)
                seen_fields.add(question.field)
            if len(selected) == 5:
                break
        return selected

    @staticmethod
    def _build_requirements(
        brief: str,
        plan: IntakePlan,
        extracted: RequirementExtraction,
        questions: list[ClarificationQuestion],
        answers: dict[str, str | None],
        mode: Literal["interactive", "unattended"],
        ingestion: IngestionResult,
    ) -> AgentRequirements:
        assumptions: list[str] = []
        fields = (
            "agent_name",
            "purpose",
            "audience",
            "scope",
            "tone",
            "must_answer_topics",
            "must_refuse_topics",
            "required_capabilities",
        )
        values: dict[str, str | list[str] | None] = {}
        for field in fields:
            value = getattr(extracted, field)
            answer = next(
                (answers[question.id] for question in questions if question.field == field),
                None,
            )
            value = _merge_requirement_value(
                value,
                answer,
                list_field=field in {
                    "must_answer_topics",
                    "must_refuse_topics",
                    "required_capabilities",
                },
            )
            values[field] = value

        history: list[ClarificationRecord] = []
        for question in questions:
            answer = answers[question.id]
            current_value = values[question.field]
            if answer is not None and answer.strip():
                status = "answered"
            elif _is_missing(current_value):
                status = "defaulted"
            else:
                status = "resolved_from_sources"
            history.append(
                ClarificationRecord(
                    question_id=question.id,
                    field=question.field,
                    question=question.question,
                    answer=answer,
                    mode=mode,
                    status=status,
                    reason=question.reason,
                )
            )

        requester_text = " ".join(
            [brief, *(answer for answer in answers.values() if answer)]
        )
        for field in ("must_answer_topics", "must_refuse_topics", "required_capabilities"):
            value = values[field]
            if not isinstance(value, list):
                continue
            strict = field == "must_refuse_topics"
            accepted = [
                topic
                for topic in value
                if (
                    _is_requested_capability(topic, requester_text)
                    if field == "required_capabilities"
                    else _traceable_topic(topic, requester_text, strict=strict)
                )
            ]
            excluded = [topic for topic in value if topic not in accepted]
            if excluded:
                assumptions.append(
                    f"Excluded model-proposed {field} not traceable to the brief or "
                    f"clarification answers: {excluded}"
                )
            values[field] = accepted

        for field, default in _CONSERVATIVE_DEFAULTS.items():
            if _is_missing(values[field]):
                values[field] = list(default) if isinstance(default, list) else default
                assumptions.append(
                    f"Used the documented conservative default for missing '{field}': {default}"
                )
        extracted_documents = [
            document.document_id
            for document in ingestion.documents
            if document.extraction_status == "extracted" and document.extracted_text.strip()
        ]
        failed_documents = [
            document.filename
            for document in ingestion.documents
            if document.extraction_status != "extracted"
        ]
        if failed_documents:
            assumptions.append(
                "These sources were not used as evidence because extraction was empty, "
                f"unsupported, or failed: {', '.join(failed_documents)}."
            )
        required_capabilities = values["required_capabilities"]
        if not isinstance(required_capabilities, list) or not required_capabilities:
            raise ValueError("At least one requested or conservative capability is required.")
        return AgentRequirements(
            original_brief=brief,
            agent_name=str(values["agent_name"]),
            purpose=str(values["purpose"]),
            audience=str(values["audience"]),
            scope=str(values["scope"]),
            tone=str(values["tone"]),
            must_answer_topics=values["must_answer_topics"] or [],
            must_refuse_topics=values["must_refuse_topics"] or [],
            required_capabilities=required_capabilities,
            assumptions=assumptions,
            clarification_history=history,
            source_document_ids=extracted_documents,
        )
