"""Conservative, brief-driven selection of registered Phase 3 tools."""

import re
from pathlib import Path

from app.ingestion.models import IngestionResult
from app.schemas.blueprint import ToolSelection
from app.schemas.intake import AgentRequirements
from app.tools.registry import ToolRegistry

_TOOL_RULES: dict[str, tuple[re.Pattern[str], str]] = {
    "calculator": (
        re.compile(
            r"\b(calculat\w*|comput\w*|arithmetic|sum|average|percentage|percent|multiply|divide)\b",
            re.IGNORECASE,
        ),
        "The brief or clarified requirements explicitly request arithmetic or calculation.",
    ),
    "current_date": (
        re.compile(
            r"\b(today|current date|current time|what day is it|date now)\b",
            re.IGNORECASE,
        ),
        "The brief or clarified requirements explicitly request the current date or time.",
    ),
    "open_meteo": (
        re.compile(
            r"\b(weather|forecast|precipitation|wind conditions|temperature forecast)\b",
            re.IGNORECASE,
        ),
        "The brief or clarified requirements explicitly request current weather or a forecast.",
    ),
    "csv_lookup": (
        re.compile(
            r"\b(csv|spreadsheet|tabular records|look ?up rows|search rows|filter rows|query rows)\b",
            re.IGNORECASE,
        ),
        "The brief or clarified requirements explicitly request lookup in supplied CSV records.",
    ),
}


def select_tools(
    requirements: AgentRequirements,
    ingestion: IngestionResult,
    registry: ToolRegistry,
) -> list[ToolSelection]:
    """Select only tools justified by the brief, answers, and available sources."""

    text = " ".join(
        [
            requirements.original_brief,
            requirements.purpose,
            requirements.scope,
            *requirements.must_answer_topics,
            *requirements.required_capabilities,
            *(
                record.answer
                for record in requirements.clarification_history
                if record.answer
            ),
        ]
    )
    csv_available = any(
        document.file_type == "csv" and document.extraction_status == "extracted"
        for document in ingestion.documents
    )
    specs = {spec.name: spec for spec in registry.list_specs()}
    selected: list[ToolSelection] = []
    for name, (pattern, rationale) in _TOOL_RULES.items():
        match = pattern.search(text)
        if match is None:
            continue
        prefix = text[max(0, match.start() - 32) : match.start()]
        if re.search(
            r"\b(?:do not|don't|never|not|no|avoid|exclude|without)\s+(?:\w+\s+){0,2}$",
            prefix,
            re.IGNORECASE,
        ):
            continue
        if name == "csv_lookup" and not csv_available:
            continue
        if name not in specs:
            raise ValueError(f"Requested Phase 3 tool is not registered: {name}")
        spec = specs[name]
        selected.append(
            ToolSelection(
                name=name,
                description=spec.description,
                rationale=rationale,
                execution_status="executable",
            )
        )
    return selected


def csv_source_paths(ingestion: IngestionResult) -> dict[str, Path]:
    """Map extracted relative CSV names to their original source paths."""

    files: dict[str, Path] = {}
    for document in ingestion.documents:
        if document.file_type != "csv" or document.extraction_status != "extracted":
            continue
        source = Path(document.source_path)
        existing = files.get(document.filename)
        if existing is not None and existing.resolve() != source.resolve():
            raise ValueError(
                f"CSV lookup cannot disambiguate duplicate filename: {document.filename}"
            )
        files[document.filename] = source
    return files
