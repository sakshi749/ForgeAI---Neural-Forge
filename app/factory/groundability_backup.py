"""Conservative capability verification against retrieval candidates and tools."""

import re

from pydantic import Field

from app.generation.model_io import (
    ModelInvocationError,
    StructuredResponseError,
    request_structured,
)
from app.ingestion.chunking import resolve_evidence
from app.ingestion.models import EvidenceRecord, IngestionResult
from app.retrieval.hybrid import HybridRetriever
from app.schemas.blueprint import (
    CapabilityAssessment,
    CapabilitySupportStatus,
    EvidenceQuote,
    GenerationLog,
    GroundabilityMatrix,
    ToolSelection,
    WorkflowEvent,
)
from app.schemas.common import ForgeModel
from app.schemas.intake import AgentRequirements
from app.tools.registry import ToolRegistry


class CapabilityVerification(ForgeModel):
    support_status: CapabilitySupportStatus
    supporting_evidence: list[EvidenceQuote] = Field(default_factory=list)
    supporting_tool_names: list[str] = Field(default_factory=list)
    coverage_explanation: str = ""
    identified_gap: str = ""
    required_agent_behavior: str = Field(min_length=1)


_TOOL_MATCHERS = {
    "calculator": re.compile(
        r"\b(calculat\w*|comput\w*|arithmetic|sum|average|percentage|percent|multiply|divide)\b",
        re.IGNORECASE,
    ),
    "current_date": re.compile(
        r"\b(today|current date|current time|what day is it|date now)\b",
        re.IGNORECASE,
    ),
    "open_meteo": re.compile(
        r"\b(weather|forecast|precipitation|wind conditions|temperature forecast)\b",
        re.IGNORECASE,
    ),
    "csv_lookup": re.compile(
        r"\b(csv|spreadsheet|tabular records|look ?up rows|search rows|filter rows|query rows)\b",
        re.IGNORECASE,
    ),
}


def _normalized(text: str) -> str:
    return " ".join(text.split())


_FACT_STOPWORDS = {
    "a", "an", "and", "answer", "based", "by", "can", "determine", "do", "from",
    "get", "give", "information", "in", "into", "is", "it", "of", "on", "or",
    "provided", "retrieve", "say", "state", "the", "this", "to", "use", "what",
    "when", "where", "which", "with", "interpret", "maintenance", "notes",
    "document", "documents", "question", "questions",
}
_VALUE_UNITS = {
    "day", "days", "week", "weeks", "month", "months", "year", "years",
    "hour", "hours", "minute", "minutes", "second", "seconds", "bar",
    "mm", "cm", "m", "km", "kg", "lb", "percent", "%",
}


def _explicit_fact_candidates(
    capability: str,
    candidates: list[EvidenceRecord],
) -> list[EvidenceQuote]:
    """Find declarative candidate sentences for a second semantic review only."""

    terms = set(re.findall(r"[a-z0-9]+", capability.casefold())) - _FACT_STOPWORDS
    if not terms:
        return []
    found: list[EvidenceQuote] = []
    for record in candidates:
        for sentence in re.split(r"(?<=[.!?])\s+|\r?\n+", record.text):
            fact = sentence.strip()
            if not fact:
                continue
            fact_terms = set(re.findall(r"[a-z0-9]+", fact.casefold()))
            overlap = terms & fact_terms
            has_explicit_value = bool(
                re.search(r"\b(?:is|are|was|were|must|shall|equals?)\b", fact, re.I)
                and re.search(r"\d|[=:]", fact)
            )
            if len(overlap) >= 2 and has_explicit_value:
                found.append(EvidenceQuote(evidence_id=record.evidence_id, quote=fact))
    return found


def _deterministic_explicit_fact_matches(
    capability: str,
    explicit_facts: list[EvidenceQuote],
    evidence_by_id: dict[str, EvidenceRecord],
) -> list[EvidenceQuote]:
    """Match the full requested subject to a cited declarative fact with an explicit value."""

    terms = {
        token.casefold()
        for token in re.findall(r"[a-z0-9]+", capability.casefold())
        if token.casefold() not in _FACT_STOPWORDS
        and token.casefold() not in _VALUE_UNITS
        and not token.isdigit()
    }
    if len(terms) < 2:
        return []

    query_values = re.findall(
        r"(-?\d+(?:\.\d+)?)\s*([a-z%]+)?",
        capability.casefold(),
    )
    query_values = [
        (value, (unit or "").rstrip("s"))
        for value, unit in query_values
    ]
    matches: list[EvidenceQuote] = []
    for candidate in explicit_facts:
        record = evidence_by_id.get(candidate.evidence_id)
        if record is None or candidate.quote not in record.text:
            continue
        fact_terms = {
            token.casefold()
            for token in re.findall(r"[a-z0-9]+", candidate.quote.casefold())
            if not token.isdigit()
        }
        if not terms.issubset(fact_terms):
            continue
        if not re.search(
            r"\b(?:is|are|was|were|must|shall|equals?)\b[^.!?\r\n]*\d",
            candidate.quote,
            re.IGNORECASE,
        ):
            continue
        fact_values = [
            (value, (unit or "").rstrip("s"))
            for value, unit in re.findall(
                r"(-?\d+(?:\.\d+)?)\s*([a-z%]+)?",
                candidate.quote.casefold(),
            )
        ]
        if query_values and not all(
            any(
                fact_value == query_value
                and (not query_unit or fact_unit == query_unit)
                for fact_value, fact_unit in fact_values
            )
            for query_value, query_unit in query_values
        ):
            continue
        matches.append(candidate)
    return matches


def _relevant_tools(
    capability: str,
    selections: list[ToolSelection],
) -> list[str]:
    return [
        selection.name
        for selection in selections
        if selection.name in _TOOL_MATCHERS
        and _TOOL_MATCHERS[selection.name].search(capability)
    ]


def _verified_record(
    evidence_id: str,
    ingestion: IngestionResult,
    evidence_by_id: dict[str, EvidenceRecord],
) -> EvidenceRecord:
    record = evidence_by_id.get(evidence_id)
    if record is None:
        raise KeyError(f"Evidence ID is absent from the Evidence Passport: {evidence_id}")
    document = next(
        (item for item in ingestion.documents if item.document_id == record.document_id),
        None,
    )
    if document is None or document.document_hash != record.document_hash:
        raise ValueError(f"Evidence source document or hash does not match: {evidence_id}")
    if document.filename != record.source_filename:
        raise ValueError(f"Evidence source filename does not match: {evidence_id}")
    if resolve_evidence(evidence_id, ingestion.documents, ingestion.evidence) != record.text:
        raise ValueError(f"Evidence source passage does not match: {evidence_id}")
    return record


class GroundabilityGuard:
    """Use hybrid retrieval and a cautious semantic verifier per capability."""

    def __init__(self, model_client, registry: ToolRegistry, *, max_model_attempts: int = 2) -> None:
        if max_model_attempts < 1:
            raise ValueError("max_model_attempts must be at least one.")
        self.model_client = model_client
        self.registry = registry
        self.max_model_attempts = max_model_attempts

    def assess(
        self,
        requirements: AgentRequirements,
        ingestion: IngestionResult,
        retriever: HybridRetriever | None,
        selected_tools: list[ToolSelection],
        generation_log: GenerationLog,
    ) -> GroundabilityMatrix:
        """Return one verified matrix row for every requested capability."""

        passport_ids = [record.evidence_id for record in ingestion.evidence]
        if len(passport_ids) != len(set(passport_ids)):
            raise ValueError("Evidence Passport contains duplicate evidence IDs.")
        evidence_by_id = {record.evidence_id: record for record in ingestion.evidence}
        registered_names = set(self.registry.names())
        selected_names = {item.name for item in selected_tools}
        if not selected_names.issubset(registered_names):
            raise ValueError(
                f"Tool selection contains unregistered names: {sorted(selected_names - registered_names)}"
            )
        assessments: list[CapabilityAssessment] = []
        for capability in requirements.required_capabilities:
            results = retriever.search(capability) if retriever is not None else []
            candidates: list[EvidenceRecord] = []
            candidate_errors: list[str] = []
            for result in results:
                try:
                    candidates.append(
                        _verified_record(result.evidence_id, ingestion, evidence_by_id)
                    )
                except (KeyError, ValueError) as exc:
                    candidate_errors.append(str(exc))
            matching_tools = _relevant_tools(capability, selected_tools)
            explicit_facts = _explicit_fact_candidates(capability, candidates)
            if not candidates and not matching_tools:
                assessments.append(
                    CapabilityAssessment(
                        requested_capability=capability,
                        support_status=CapabilitySupportStatus.UNSUPPORTED,
                        coverage_explanation="No verified source passage or directly applicable approved tool was found.",
                        identified_gap="No evidence or tool can establish this capability.",
                        required_agent_behavior=(
                            "Refuse unsupported factual claims and explain that the source set does not establish this capability."
                        ),
                        verification_error="; ".join(candidate_errors) or None,
                        verification_judgments=[
                            {
                                "stage": "initial",
                                "support_status": CapabilitySupportStatus.UNSUPPORTED,
                                "rationale": "No verified passage or applicable tool candidate was found.",
                            }
                        ],
                    )
                )
                continue
            try:
                verdict = request_structured(
                    self.model_client,
                    operation=f"capability_verification:{capability}",
                    prompt_name="capability_verification.md",
                    payload={
                        "requested_capability": capability,
                        "evidence_candidates": [
                            {
                                "evidence_id": record.evidence_id,
                                "document_id": record.document_id,
                                "source_filename": record.source_filename,
                                "source_reference": record.source_reference,
                                "text": record.text,
                            }
                            for record in candidates
                        ],
                        "executable_tool_candidates": [
                            item.model_dump(mode="json")
                            for item in selected_tools
                            if item.name in matching_tools
                        ],
                    },
                    response_model=CapabilityVerification,
                    call_log=generation_log.model_calls,
                    max_attempts=self.max_model_attempts,
                )
            except (ModelInvocationError, StructuredResponseError) as exc:
                generation_log.events.append(
                    WorkflowEvent(
                        stage="groundability",
                        status="failed",
                        detail=f"{capability}: {exc}",
                    )
                )
                assessments.append(
                    CapabilityAssessment(
                        requested_capability=capability,
                        support_status=(
                            CapabilitySupportStatus.UNCERTAIN
                            if explicit_facts
                            else CapabilitySupportStatus.UNSUPPORTED
                        ),
                        candidate_evidence_ids=[item.evidence_id for item in candidates],
                        explicit_fact_candidates=explicit_facts,
                        coverage_explanation="Semantic verification did not complete; support was not assumed.",
                        identified_gap="A valid semantic verification result is unavailable.",
                        required_agent_behavior=(
                            "Do not answer this capability until verified evidence or an approved tool is available."
                        ),
                        verification_error=str(exc),
                        verification_judgments=[
                            {
                                "stage": "initial",
                                "support_status": CapabilitySupportStatus.UNCERTAIN,
                                "rationale": str(exc),
                            }
                        ],
                    )
                )
                continue

            judgments = [
                {
                    "stage": "initial",
                    "support_status": verdict.support_status,
                    "rationale": " ".join(
                        part
                        for part in (
                            verdict.coverage_explanation,
                            verdict.identified_gap,
                        )
                        if part
                    ),
                    "supporting_evidence": [
                        item.model_dump(mode="json")
                        for item in verdict.supporting_evidence
                    ],
                }
            ]
            valid_quotes: list[EvidenceQuote] = []
            valid_documents: set[str] = set()
            invalid_references: list[str] = list(candidate_errors)
            candidate_ids = {item.evidence_id for item in candidates}
            for citation in verdict.supporting_evidence:
                if citation.evidence_id not in candidate_ids:
                    invalid_references.append(
                        f"Verifier cited an unreturned or unknown evidence ID: {citation.evidence_id}"
                    )
                    continue
                record = evidence_by_id.get(citation.evidence_id)
                if record is None or _normalized(citation.quote) not in _normalized(record.text):
                    invalid_references.append(
                        f"Verifier quote is not an exact source substring: {citation.evidence_id}"
                    )
                    continue
                valid_quotes.append(citation)
                valid_documents.add(record.document_id)
            invalid_tools = sorted(set(verdict.supporting_tool_names) - set(matching_tools))
            if invalid_tools:
                invalid_references.append(
                    f"Verifier cited tools not selected for this capability: {', '.join(invalid_tools)}"
                )
            valid_tools = sorted(set(verdict.supporting_tool_names) & set(matching_tools))
            has_grounding = bool(valid_quotes or valid_tools)
            status = verdict.support_status
            if invalid_references or (status != CapabilitySupportStatus.UNSUPPORTED and not has_grounding):
                status = CapabilitySupportStatus.UNSUPPORTED
            adjudication_error: str | None = None
            invalid_adjudication = False
            if explicit_facts and status != CapabilitySupportStatus.SUPPORTED:
                try:
                    adjudication = request_structured(
                        self.model_client,
                        operation=f"capability_adjudication:{capability}",
                        prompt_name="groundability_adjudication.md",
                        payload={
                            "requested_capability": capability,
                            "initial_judgment": {
                                "status": verdict.support_status.value,
                                "rationale": verdict.coverage_explanation,
                                "identified_gap": verdict.identified_gap,
                            },
                            "explicit_fact_candidates": [
                                {
                                    "evidence_id": item.evidence_id,
                                    "quote": item.quote,
                                }
                                for item in explicit_facts
                            ],
                            "evidence_candidates": [
                                {
                                    "evidence_id": item.evidence_id,
                                    "document_id": item.document_id,
                                    "source_filename": item.source_filename,
                                    "text": item.text,
                                }
                                for item in candidates
                            ],
                            "executable_tool_candidates": [
                                item.model_dump(mode="json")
                                for item in selected_tools
                                if item.name in matching_tools
                            ],
                        },
                        response_model=CapabilityVerification,
                        call_log=generation_log.model_calls,
                        max_attempts=self.max_model_attempts,
                    )
                    judgments.append(
                        {
                            "stage": "adjudication",
                            "support_status": adjudication.support_status,
                            "rationale": " ".join(
                                part
                                for part in (
                                    adjudication.coverage_explanation,
                                    adjudication.identified_gap,
                                )
                                if part
                            ),
                            "supporting_evidence": [
                                item.model_dump(mode="json")
                                for item in adjudication.supporting_evidence
                            ],
                        }
                    )
                    adjudication_quotes: list[EvidenceQuote] = []
                    adjudication_documents: set[str] = set()
                    explicit_fact_by_evidence = {
                        item.evidence_id: item.quote for item in explicit_facts
                    }
                    for citation in adjudication.supporting_evidence:
                        record = evidence_by_id.get(citation.evidence_id)
                        explicit_fact = explicit_fact_by_evidence.get(citation.evidence_id)
                        if (
                            citation.evidence_id in candidate_ids
                            and explicit_fact is not None
                            and _normalized(citation.quote) == _normalized(explicit_fact)
                            and _normalized(citation.quote) in _normalized(record.text)
                        ):
                            adjudication_quotes.append(citation)
                            adjudication_documents.add(record.document_id)
                    adjudication_tools = sorted(
                        set(adjudication.supporting_tool_names) & set(matching_tools)
                    )
                    unauthorized_adjudication_tools = (
                        set(adjudication.supporting_tool_names) - set(matching_tools)
                    )
                    invalid_adjudication_evidence = (
                        len(adjudication_quotes) != len(adjudication.supporting_evidence)
                    )
                    invalid_adjudication = bool(
                        unauthorized_adjudication_tools
                        or invalid_adjudication_evidence
                    )
                    if (
                        adjudication.support_status == CapabilitySupportStatus.SUPPORTED
                        and adjudication_quotes
                        and not unauthorized_adjudication_tools
                        and not invalid_adjudication_evidence
                        and not invalid_references
                    ):
                        status = CapabilitySupportStatus.SUPPORTED
                        valid_quotes = adjudication_quotes
                        valid_documents = adjudication_documents
                        valid_tools = adjudication_tools
                    elif verdict.support_status != adjudication.support_status:
                        status = CapabilitySupportStatus.UNCERTAIN
                        valid_quotes = []
                        valid_documents = set()
                        valid_tools = []
                    elif adjudication.support_status == CapabilitySupportStatus.UNSUPPORTED:
                        status = CapabilitySupportStatus.UNCERTAIN
                        valid_quotes = []
                        valid_documents = set()
                        valid_tools = []
                    else:
                        status = adjudication.support_status
                        valid_quotes = adjudication_quotes
                        valid_documents = adjudication_documents
                        valid_tools = adjudication_tools
                    if unauthorized_adjudication_tools or invalid_adjudication_evidence or invalid_references:
                        status = CapabilitySupportStatus.UNCERTAIN
                        valid_quotes = []
                        valid_documents = set()
                        valid_tools = []
                except (ModelInvocationError, StructuredResponseError) as exc:
                    adjudication_error = str(exc)
                    status = CapabilitySupportStatus.UNCERTAIN
                    valid_quotes = []
                    valid_documents = set()
                    valid_tools = []
                    judgments.append(
                        {
                            "stage": "adjudication",
                            "support_status": CapabilitySupportStatus.UNCERTAIN,
                            "rationale": f"Second semantic verification failed: {exc}",
                        }
                    )
            deterministic_quotes = _deterministic_explicit_fact_matches(
                capability,
                explicit_facts,
                evidence_by_id,
            )
            review_required = bool(
                deterministic_quotes
                and status != CapabilitySupportStatus.SUPPORTED
                and not invalid_references
                and not invalid_adjudication
                and not adjudication_error
            )
            if review_required:
                status = CapabilitySupportStatus.SUPPORTED
                valid_quotes = deterministic_quotes
                valid_documents = {
                    evidence_by_id[item.evidence_id].document_id
                    for item in deterministic_quotes
                }
                valid_tools = []
                identified_gap = ""
                coverage_explanation = (
                    "Semantic verification was incomplete, but a deterministic check matched "
                    "all requested subject terms and any stated numeric value to a verbatim "
                    "declarative source fact. The semantic disagreement is retained for review."
                )
                required_agent_behavior = (
                    "Answer only with the explicitly matched source fact; the semantic "
                    "disagreement remains flagged for human review."
                )
                judgments.append(
                    {
                        "stage": "deterministic",
                        "support_status": CapabilitySupportStatus.SUPPORTED,
                        "rationale": (
                            "Exact subject terms and explicit value matched verified Evidence "
                            "Passport text."
                        ),
                        "supporting_evidence": [
                            item.model_dump(mode="json")
                            for item in deterministic_quotes
                        ],
                    }
                )
            else:
                coverage_explanation = verdict.coverage_explanation
                identified_gap = (
                    "; ".join(filter(None, [verdict.identified_gap, *invalid_references]))
                )
                required_agent_behavior = verdict.required_agent_behavior
            assessments.append(
                CapabilityAssessment(
                    requested_capability=capability,
                    support_status=status,
                    supporting_evidence_ids=(
                        [citation.evidence_id for citation in valid_quotes]
                        if status != CapabilitySupportStatus.UNSUPPORTED
                        else []
                    ),
                    supporting_document_ids=(
                        sorted(valid_documents)
                        if status != CapabilitySupportStatus.UNSUPPORTED
                        else []
                    ),
                    supporting_tool_names=(
                        valid_tools if status != CapabilitySupportStatus.UNSUPPORTED else []
                    ),
                    candidate_evidence_ids=[item.evidence_id for item in candidates],
                    explicit_fact_candidates=explicit_facts,
                    coverage_explanation=coverage_explanation,
                    identified_gap=identified_gap,
                    required_agent_behavior=required_agent_behavior,
                    verification_error="; ".join(
                        filter(
                            None,
                            [
                                "; ".join(invalid_references),
                                adjudication_error,
                            ],
                        )
                    )
                    or None,
                    review_required=review_required,
                    verification_judgments=judgments,
                )
            )
        return GroundabilityMatrix(
            requirement_id=requirements.id,
            assessments=assessments,
        )
