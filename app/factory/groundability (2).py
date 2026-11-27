
"""Evidence-first groundability assessment for NeuralForge."""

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
        r"\b(calculat\w*|comput\w*|arithmetic|sum|average|"
        r"percentage|percent|multiply|divide)\b", re.I
    ),
    "current_date": re.compile(
        r"\b(today|current date|current time|what day is it|date now)\b",
        re.I,
    ),
    "open_meteo": re.compile(
        r"\b(weather|forecast|precipitation|wind conditions|"
        r"temperature forecast)\b", re.I
    ),
    "csv_lookup": re.compile(
        r"\b(csv|spreadsheet|tabular records|look ?up rows|"
        r"search rows|filter rows|query rows)\b", re.I
    ),
}

_FACT_STOPWORDS = {
    "a", "an", "and", "answer", "based", "by", "can",
    "determine", "do", "from", "get", "give", "information",
    "in", "into", "is", "it", "of", "on", "or", "provided",
    "retrieve", "say", "state", "the", "this", "to", "use",
    "what", "when", "where", "which", "with", "interpret",
    "maintenance", "notes", "document", "documents",
    "question", "questions",
}

_VALUE_UNITS = {
    "day", "days", "week", "weeks", "month", "months",
    "year", "years", "hour", "hours", "minute", "minutes",
    "second", "seconds", "bar", "mm", "cm", "m", "km",
    "kg", "lb", "percent",
}

_RULE_WORDS = re.compile(
    r"\b(must|may|shall|cannot|require[sd]?|eligible|"
    r"approval|within|days?|hours?|accrued|capped|"
    r"submitted|submit|filed|claims?|requests?|"
    r"attendance|reimbursement)\b",
    re.I,
)


def _normalized(text: str) -> str:
    return " ".join(text.split())


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.casefold()))


def _stem(word: str) -> str:
    word = word.casefold()

    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"

    if word.endswith("s") and len(word) > 3:
        return word[:-1]

    return word


def _subject(capability: str) -> str:
    subject = capability.casefold().replace("_", " ").strip()

    prefixes = (
        "answer questions about ",
        "answer question about ",
        "provide information about ",
    )

    for prefix in prefixes:
        if subject.startswith(prefix):
            subject = subject[len(prefix):]
            break

    return subject


def _explicit_fact_candidates(
    capability: str,
    candidates: list[EvidenceRecord],
) -> list[EvidenceQuote]:
    """Collect explicit facts for semantic adjudication."""

    terms = _tokens(_subject(capability)) - _FACT_STOPWORDS

    if not terms:
        return []

    found = []
    seen = set()

    for record in candidates:
        sentences = re.split(
            r"(?<=[.!?])\s+|\r?\n+",
            record.text,
        )

        for sentence in sentences:
            fact = sentence.strip()

            if not fact:
                continue

            fact_terms = _tokens(fact)
            overlap = terms & fact_terms

            has_value = bool(
                re.search(r"\d|[=:]", fact)
                and re.search(
                    r"\b(is|are|was|were|must|shall|"
                    r"equals?|may|require[sd]?|"
                    r"accrued|capped)\b",
                    fact,
                    re.I,
                )
            )

            if len(overlap) >= 2 and has_value:
                key = (record.evidence_id, fact)

                if key not in seen:
                    seen.add(key)
                    found.append(
                        EvidenceQuote(
                            evidence_id=record.evidence_id,
                            quote=fact,
                        )
                    )

    return found


def _deterministic_explicit_fact_matches(
    capability: str,
    explicit_facts: list[EvidenceQuote],
    evidence_by_id: dict[str, EvidenceRecord],
) -> list[EvidenceQuote]:
    """Conservatively match explicit requested facts and values."""

    terms = {
        token for token in _tokens(_subject(capability))
        if token not in _FACT_STOPWORDS
        and token not in _VALUE_UNITS
        and not token.isdigit()
    }

    if len(terms) < 2:
        return []

    query_values = re.findall(
        r"(-?\d+(?:\.\d+)?)\s*([a-z%]+)?",
        capability.casefold(),
    )

    matches = []

    for candidate in explicit_facts:
        record = evidence_by_id.get(candidate.evidence_id)

        if record is None or candidate.quote not in record.text:
            continue

        fact_terms = _tokens(candidate.quote)

        if not terms.issubset(fact_terms):
            continue

        if not re.search(
            r"\b(is|are|was|were|must|shall|"
            r"equals?|may|require[sd]?)\b[^.!?\r\n]*\d",
            candidate.quote,
            re.I,
        ):
            continue

        fact_values = re.findall(
            r"(-?\d+(?:\.\d+)?)\s*([a-z%]+)?",
            candidate.quote.casefold(),
        )

        def normalize_value(item):
            number, unit = item
            return number, unit.rstrip("s")

        normalized_facts = {
            normalize_value(item) for item in fact_values
        }

        values_match = all(
            any(
                fv == value
                and (not unit or fu == unit.rstrip("s"))
                for fv, fu in normalized_facts
            )
            for value, unit in query_values
        )

        if values_match:
            matches.append(candidate)

    return matches


def _topic_coverage_quotes(
    capability: str,
    candidates: list[EvidenceRecord],
) -> list[EvidenceQuote]:
    """Verify coverage of document-QA topics using source rules.

    This does not grant permission to answer missing personal facts.
    """

    match = re.fullmatch(
        r"answer_questions_about_(.+?)_polic(?:y|ies)",
        capability.casefold(),
    )

    if not match:
        return []

    topic = match.group(1).replace("_", " ").strip()

    aliases = {
        "leave": {"leave", "annual", "sick"},
        "attendance": {"attendance"},
        "remote work": {"remote", "work"},
        "reimbursement": {
            "reimbursement", "reimburse", "expense",
        },
        "reimbursements": {
            "reimbursement", "reimburse", "expense",
        },
    }

    required = {
        _stem(token)
        for token in re.findall(r"[a-z]+", topic)
    }

    topic_aliases = aliases.get(topic)

    found = []
    seen = set()

    for record in candidates:
        for line in record.text.splitlines():
            rule = line.strip()

            if not rule:
                continue

            words = {
                _stem(token)
                for token in re.findall(
                    r"[a-z]+", rule.casefold()
                )
            }

            if topic_aliases:
                matched = bool(
                    words & {
                        _stem(token)
                        for token in topic_aliases
                    }
                )
            else:
                matched = bool(
                    required and required.issubset(words)
                )

            if not matched:
                continue

            if not (
                _RULE_WORDS.search(rule)
                or re.search(r"\d", rule)
            ):
                continue

            if rule not in record.text:
                continue

            key = (record.evidence_id, rule)

            if key in seen:
                continue

            seen.add(key)

            found.append(
                EvidenceQuote(
                    evidence_id=record.evidence_id,
                    quote=rule,
                )
            )

    return found


def _relevant_tools(
    capability: str,
    selections: list[ToolSelection],
) -> list[str]:
    return [
        item.name
        for item in selections
        if item.name in _TOOL_MATCHERS
        and _TOOL_MATCHERS[item.name].search(capability)
    ]


def _verified_record(
    evidence_id: str,
    ingestion: IngestionResult,
    evidence_by_id: dict[str, EvidenceRecord],
) -> EvidenceRecord:
    """Verify evidence against its original document and hash."""

    record = evidence_by_id.get(evidence_id)

    if record is None:
        raise KeyError(
            f"Unknown Evidence Passport ID: {evidence_id}"
        )

    document = next(
        (
            item for item in ingestion.documents
            if item.document_id == record.document_id
        ),
        None,
    )

    if document is None:
        raise ValueError("Evidence source document is missing.")

    if document.document_hash != record.document_hash:
        raise ValueError("Evidence document hash mismatch.")

    if document.filename != record.source_filename:
        raise ValueError("Evidence source filename mismatch.")

    actual = resolve_evidence(
        evidence_id,
        ingestion.documents,
        ingestion.evidence,
    )

    if actual != record.text:
        raise ValueError("Evidence passage mismatch.")

    return record


def _behavior_capability(capability: str) -> bool:
    """Recognize agent instructions, not factual knowledge."""

    text = capability.casefold()

    return text.startswith((
        "cite_",
        "ask_for_clarification",
        "refuse_",
    ))


class GroundabilityGuard:
    """Evidence-aware capability assessment."""

    def __init__(
        self,
        model_client,
        registry: ToolRegistry,
        *,
        max_model_attempts: int = 2,
    ) -> None:
        if max_model_attempts < 1:
            raise ValueError(
                "max_model_attempts must be at least one."
            )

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

        passport_ids = [
            item.evidence_id for item in ingestion.evidence
        ]

        if len(passport_ids) != len(set(passport_ids)):
            raise ValueError("Duplicate Evidence Passport IDs.")

        evidence_by_id = {
            item.evidence_id: item
            for item in ingestion.evidence
        }

        registered = set(self.registry.names())

        selected = {
            item.name for item in selected_tools
        }

        if not selected.issubset(registered):
            raise ValueError(
                "Tool selection contains unregistered tools."
            )

        assessments = []

        for capability in requirements.required_capabilities:

            results = (
                retriever.search(capability)
                if retriever is not None else []
            )

            candidates = []
            candidate_errors = []

            for result in results:
                try:
                    record = _verified_record(
                        result.evidence_id,
                        ingestion,
                        evidence_by_id,
                    )
                    candidates.append(record)
                except (KeyError, ValueError) as exc:
                    candidate_errors.append(str(exc))

            candidate_ids = [
                item.evidence_id for item in candidates
            ]

            matching_tools = _relevant_tools(
                capability,
                selected_tools,
            )

            # Agent behaviors are validated as instructions.
            # Their execution is checked separately by the runner.
            if _behavior_capability(capability):
                assessments.append(
                    CapabilityAssessment(
                        requested_capability=capability,
                        support_status=(
                            CapabilitySupportStatus.PARTIALLY_SUPPORTED
                        ),
                        candidate_evidence_ids=candidate_ids,
                        coverage_explanation=(
                            "This is an agent behavioral requirement, "
                            "not a document fact. The behavior must be "
                            "verified by runtime evaluations."
                        ),
                        identified_gap=(
                            "Behavioral execution not verified at "
                            "requirements stage."
                        ),
                        required_agent_behavior=(
                            "Enforce this instruction during runtime "
                            "and validate it through evaluations."
                        ),
                        review_required=True,
                        verification_judgments=[{
                            "stage": "deterministic",
                            "support_status": (
                                CapabilitySupportStatus.PARTIALLY_SUPPORTED
                            ),
                            "rationale": (
                                "Behavioral capability separated from "
                                "document factual coverage."
                            ),
                        }],
                    )
                )
                continue

            topic_quotes = _topic_coverage_quotes(
                capability,
                candidates,
            )

            # Verified policy rules establish topic coverage,
            # but not employee-specific answers.
            if topic_quotes and not candidate_errors:

                evidence_ids = list(dict.fromkeys(
                    quote.evidence_id for quote in topic_quotes
                ))

                document_ids = sorted({
                    evidence_by_id[eid].document_id
                    for eid in evidence_ids
                })

                assessments.append(
                    CapabilityAssessment(
                        requested_capability=capability,
                        support_status=(
                            CapabilitySupportStatus.SUPPORTED
                        ),
                        supporting_evidence_ids=evidence_ids,
                        supporting_document_ids=document_ids,
                        candidate_evidence_ids=candidate_ids,
                        explicit_fact_candidates=topic_quotes,
                        coverage_explanation=(
                            "Verified source passages contain explicit "
                            "rules about this policy topic."
                        ),
                        identified_gap=(
                            "Personal records and facts absent from "
                            "the source documents remain unsupported."
                        ),
                        required_agent_behavior=(
                            "Answer only questions grounded in actual "
                            "retrieved passages. Cite valid evidence "
                            "and refuse missing personal information."
                        ),
                        verification_judgments=[{
                            "stage": "deterministic",
                            "support_status": (
                                CapabilitySupportStatus.SUPPORTED
                            ),
                            "rationale": (
                                "Policy topic matched verified source "
                                "rules with valid Evidence Passport IDs."
                            ),
                            "supporting_evidence": [
                                quote.model_dump(mode="json")
                                for quote in topic_quotes
                            ],
                        }],
                    )
                )
                continue

            explicit_facts = _explicit_fact_candidates(
                capability,
                candidates,
            )

            if not candidates and not matching_tools:
                assessments.append(
                    CapabilityAssessment(
                        requested_capability=capability,
                        support_status=(
                            CapabilitySupportStatus.UNSUPPORTED
                        ),
                        coverage_explanation=(
                            "No verified evidence or applicable tool."
                        ),
                        identified_gap=(
                            "Requested capability cannot be established."
                        ),
                        required_agent_behavior=(
                            "Refuse unsupported factual claims."
                        ),
                        verification_error=(
                            "; ".join(candidate_errors) or None
                        ),
                    )
                )
                continue

            # General capabilities still receive semantic verification.
            try:
                verdict = request_structured(
                    self.model_client,
                    operation=(
                        f"capability_verification:{capability}"
                    ),
                    prompt_name="capability_verification.md",
                    payload={
                        "requested_capability": capability,
                        "evidence_candidates": [
                            {
                                "evidence_id": item.evidence_id,
                                "document_id": item.document_id,
                                "source_filename": item.source_filename,
                                "source_reference": item.source_reference,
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

            except (
                ModelInvocationError,
                StructuredResponseError,
            ) as exc:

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
                        candidate_evidence_ids=candidate_ids,
                        explicit_fact_candidates=explicit_facts,
                        coverage_explanation=(
                            "Semantic verification did not complete."
                        ),
                        identified_gap=(
                            "A reliable verification result is missing."
                        ),
                        required_agent_behavior=(
                            "Do not invent unsupported facts."
                        ),
                        verification_error=str(exc),
                    )
                )
                continue

            judgments = [{
                "stage": "initial",
                "support_status": verdict.support_status,
                "rationale": (
                    verdict.coverage_explanation
                    + " "
                    + verdict.identified_gap
                ).strip(),
                "supporting_evidence": [
                    quote.model_dump(mode="json")
                    for quote in verdict.supporting_evidence
                ],
            }]

            valid_quotes = []
            valid_documents = set()
            invalid_references = list(candidate_errors)

            allowed_ids = set(candidate_ids)

            for quote in verdict.supporting_evidence:
                if quote.evidence_id not in allowed_ids:
                    invalid_references.append(
                        "Unknown verifier evidence ID."
                    )
                    continue

                record = evidence_by_id.get(quote.evidence_id)

                if (
                    record is None
                    or _normalized(quote.quote)
                    not in _normalized(record.text)
                ):
                    invalid_references.append(
                        "Verifier quote is not in the source."
                    )
                    continue

                valid_quotes.append(quote)
                valid_documents.add(record.document_id)

            invalid_tools = (
                set(verdict.supporting_tool_names)
                - set(matching_tools)
            )

            if invalid_tools:
                invalid_references.append(
                    "Verifier selected unauthorized tools."
                )

            valid_tools = sorted(
                set(verdict.supporting_tool_names)
                & set(matching_tools)
            )

            status = verdict.support_status

            if invalid_references:
                status = CapabilitySupportStatus.UNCERTAIN

            elif (
                status == CapabilitySupportStatus.SUPPORTED
                and not valid_quotes
                and not valid_tools
            ):
                status = CapabilitySupportStatus.UNCERTAIN

            deterministic_quotes = (
                _deterministic_explicit_fact_matches(
                    capability,
                    explicit_facts,
                    evidence_by_id,
                )
            )

            review_required = False

            if (
                deterministic_quotes
                and status != CapabilitySupportStatus.SUPPORTED
                and not invalid_references
            ):
                status = CapabilitySupportStatus.SUPPORTED
                valid_quotes = deterministic_quotes
                valid_documents = {
                    evidence_by_id[item.evidence_id].document_id
                    for item in deterministic_quotes
                }
                valid_tools = []
                review_required = True

                judgments.append({
                    "stage": "deterministic",
                    "support_status": (
                        CapabilitySupportStatus.SUPPORTED
                    ),
                    "rationale": (
                        "Exact requested subject and values matched "
                        "verified source facts. Semantic disagreement "
                        "remains flagged for review."
                    ),
                    "supporting_evidence": [
                        item.model_dump(mode="json")
                        for item in deterministic_quotes
                    ],
                })

            assessments.append(
                CapabilityAssessment(
                    requested_capability=capability,
                    support_status=status,
                    supporting_evidence_ids=[
                        quote.evidence_id for quote in valid_quotes
                    ],
                    supporting_document_ids=sorted(valid_documents),
                    supporting_tool_names=valid_tools,
                    candidate_evidence_ids=candidate_ids,
                    explicit_fact_candidates=explicit_facts,
                    coverage_explanation=(
                        verdict.coverage_explanation
                    ),
                    identified_gap=(
                        verdict.identified_gap
                        + (
                            "; " + "; ".join(invalid_references)
                            if invalid_references else ""
                        )
                    ),
                    required_agent_behavior=(
                        verdict.required_agent_behavior
                    ),
                    verification_error=(
                        "; ".join(invalid_references) or None
                    ),
                    review_required=review_required,
                    verification_judgments=judgments,
                )
            )

        return GroundabilityMatrix(
            requirement_id=requirements.id,
            assessments=assessments,
        )
