"""Phase 3 intake-to-blueprint workflow and artifact export."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from app.config import Settings, get_settings
from app.factory.blueprint import BlueprintGenerator
from app.factory.groundability import GroundabilityGuard
from app.factory.tool_selection import csv_source_paths, select_tools
from app.generation.model_io import ModelInvocationError, StructuredResponseError
from app.ingestion import IngestionResult, ingest_directory, write_ingestion_artifacts
from app.intake import IntakeInterviewer
from app.retrieval import EmbeddingProvider, HybridRetriever, SentenceTransformerEmbeddings
from app.schemas.blueprint import (
    AgentBlueprint,
    BlueprintValidation,
    CapabilitySupportStatus,
    GenerationLog,
    GroundabilityMatrix,
    ValidationIssue,
    WorkflowEvent,
)
from app.schemas.intake import AgentRequirements
from app.storage import ArtifactStore
from app.tools.phase3 import build_phase3_registry


@dataclass
class BlueprintWorkflowResult:
    """Machine-readable output of one intake, grounding, and generation run."""

    requirements: AgentRequirements
    ingestion: IngestionResult
    matrix: GroundabilityMatrix
    blueprint: AgentBlueprint | None
    validation: BlueprintValidation
    generation_log: GenerationLog
    artifact_directory: Path


class BlueprintWorkflow:
    """Run document inspection, intake, groundability, generation, and export."""

    def __init__(
        self,
        model_client,
        *,
        settings: Settings | None = None,
        embeddings: EmbeddingProvider | None = None,
        max_validation_attempts: int = 2,
    ) -> None:
        if max_validation_attempts < 1:
            raise ValueError("max_validation_attempts must be at least one.")
        self.model_client = model_client
        self.settings = settings or get_settings()
        self.embeddings = embeddings
        self.max_validation_attempts = max_validation_attempts

    def run(
        self,
        brief: str,
        documents_directory: Path,
        output_directory: Path,
        *,
        mode: Literal["interactive", "unattended"] = "interactive",
        input_fn: Callable[[str], str] | None = None,
    ) -> BlueprintWorkflowResult:
        """Create requirements and a guarded blueprint from a brief and source folder."""

        if mode not in {"interactive", "unattended"}:
            raise ValueError("mode must be 'interactive' or 'unattended'.")
        if not brief.strip():
            raise ValueError("The user brief cannot be blank.")
        output_directory = Path(output_directory)
        store = ArtifactStore(output_directory)
        log = GenerationLog(
            model=str(getattr(self.model_client, "model_name", self.settings.model_name))
        )
        log.events.append(
            WorkflowEvent(stage="document_inspection", status="started", detail=str(documents_directory))
        )
        ingestion = ingest_directory(documents_directory, settings=self.settings)
        evidence_directory = output_directory / "evidence"
        write_ingestion_artifacts(
            ingestion,
            evidence_directory,
            embedding_model=self.settings.embedding_model,
            top_k=self.settings.retrieval_top_k,
            rrf_k=self.settings.retrieval_rrf_k,
            semantic_weight=self.settings.semantic_weight,
            bm25_weight=self.settings.bm25_weight,
        )
        log.events.append(
            WorkflowEvent(
                stage="document_inspection",
                status="completed",
                detail=(
                    f"{len(ingestion.documents)} documents inspected; "
                    f"{len(ingestion.evidence)} evidence chunks extracted."
                ),
            )
        )

        retriever: HybridRetriever | None = None
        if ingestion.evidence:
            retriever = HybridRetriever(
                self.embeddings or SentenceTransformerEmbeddings(self.settings.embedding_model),
                top_k=self.settings.retrieval_top_k,
                rrf_k=self.settings.retrieval_rrf_k,
                semantic_weight=self.settings.semantic_weight,
                bm25_weight=self.settings.bm25_weight,
                chunk_size=ingestion.chunk_size,
                chunk_overlap=ingestion.chunk_overlap,
            )
            retriever.build(ingestion.evidence)
            retriever.save(evidence_directory / "index")
        else:
            log.events.append(
                WorkflowEvent(
                    stage="retrieval_index",
                    status="skipped",
                    detail="No extracted evidence chunks were available.",
                )
            )
        intake_candidates = retriever.search(brief) if retriever is not None else []
        intake_records = [
            next(
                item
                for item in ingestion.evidence
                if item.evidence_id == result.evidence_id
            )
            for result in intake_candidates
        ]

        registry = build_phase3_registry(csv_source_paths(ingestion))
        interviewer = IntakeInterviewer(
            self.model_client,
            max_model_attempts=self.max_validation_attempts,
        )
        try:
            requirements = interviewer.interview(
                brief,
                ingestion,
                intake_records,
                mode=mode,
                call_log=log.model_calls,
                input_fn=input_fn,
            )
        except (ModelInvocationError, StructuredResponseError) as exc:
            log.events.append(
                WorkflowEvent(stage="intake", status="failed", detail=str(exc))
            )
            log.prompt_versions = sorted(
                {record.prompt_version for record in log.model_calls}
            )
            store.save_text("original_brief.txt", brief)
            store.save_json(
                "clarification_history.json",
                {"mode": mode, "status": "failed", "history": []},
            )
            store.save_json(
                "blueprint_validation.json",
                BlueprintValidation(
                    passed=False,
                    attempts=0,
                    issues=[
                        ValidationIssue(
                            code="intake_model_failure",
                            message=f"Intake could not produce validated requirements: {exc}",
                        )
                    ],
                ),
            )
            store.save_json("generation_log.json", log)
            raise
        selected_tools = select_tools(requirements, ingestion, registry)
        requirements = requirements.model_copy(
            update={"required_tools": [tool.name for tool in selected_tools]}
        )
        log.requirement_id = requirements.id
        log.events.append(
            WorkflowEvent(
                stage="intake",
                status="completed",
                detail=(
                    f"Requirements captured; {len(requirements.clarification_history)} "
                    f"clarification(s), {len(selected_tools)} tool(s) selected."
                ),
            )
        )

        log.events.append(
            WorkflowEvent(stage="groundability", status="started", detail="Verifying requested capabilities.")
        )
        matrix = GroundabilityGuard(
            self.model_client,
            registry,
            max_model_attempts=self.max_validation_attempts,
        ).assess(requirements, ingestion, retriever, selected_tools, log)
        supported = [
            item.requested_capability
            for item in matrix.assessments
            if item.support_status == CapabilitySupportStatus.SUPPORTED
        ]
        unsupported = [
            item.requested_capability
            for item in matrix.assessments
            if item.support_status != CapabilitySupportStatus.SUPPORTED
        ]
        requirements = requirements.model_copy(
            update={
                "supported_capabilities": supported,
                "unsupported_capabilities": unsupported,
            }
        )
        log.events.append(
            WorkflowEvent(
                stage="groundability",
                status="completed",
                detail=f"{len(supported)} supported; {len(unsupported)} partial or unsupported.",
            )
        )

        blueprint, validation = BlueprintGenerator(
            self.model_client,
            self.settings,
            registry,
            max_attempts=self.max_validation_attempts,
        ).generate(
            requirements,
            matrix,
            ingestion,
            retriever,
            selected_tools,
            log,
        )
        log.events.append(
            WorkflowEvent(
                stage="blueprint_validation",
                status="completed" if validation.passed else "failed",
                detail=f"{len(validation.issues)} validation issue(s).",
            )
        )
        log.prompt_versions = sorted(
            {record.prompt_version for record in log.model_calls}
        )
        self._export(
            store,
            brief,
            requirements,
            matrix,
            blueprint,
            validation,
            log,
            mode,
        )
        return BlueprintWorkflowResult(
            requirements=requirements,
            ingestion=ingestion,
            matrix=matrix,
            blueprint=blueprint,
            validation=validation,
            generation_log=log,
            artifact_directory=output_directory,
        )

    @staticmethod
    def _export(
        store: ArtifactStore,
        brief: str,
        requirements: AgentRequirements,
        matrix: GroundabilityMatrix,
        blueprint: AgentBlueprint | None,
        validation: BlueprintValidation,
        log: GenerationLog,
        mode: str,
    ) -> None:
        log.events.append(
            WorkflowEvent(stage="artifact_export", status="started", detail=str(store.root))
        )
        store.save_text("original_brief.txt", brief)
        store.save_json(
            "clarification_history.json",
            {
                "mode": mode,
                "questions_asked": len(requirements.clarification_history),
                "history": [
                    record.model_dump(mode="json")
                    for record in requirements.clarification_history
                ],
            },
        )
        store.save_json("requirements.json", requirements)
        store.save_json("groundability_matrix.json", matrix)
        if blueprint is not None and validation.passed:
            store.save_yaml("agent_definition.yaml", blueprint)
        store.save_json("blueprint_validation.json", validation)
        log.events.append(
            WorkflowEvent(
                stage="artifact_export",
                status="completed",
                detail="Phase 3 artifacts saved.",
            )
        )
        store.save_json("generation_log.json", log)
