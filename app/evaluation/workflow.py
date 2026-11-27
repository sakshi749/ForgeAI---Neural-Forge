"""Persistence-first evaluation workflow around the generic agent runtime."""

import time
from datetime import datetime, timezone
from pathlib import Path

from pydantic import ValidationError

from app.evaluation.generator import EvaluationCaseGenerator, EvaluationCaseValidator
from app.evaluation.judge import (
    EvaluationJudge,
    build_scorecard,
    make_execution_error,
    make_not_executed,
    scorecard_markdown,
)
from app.schemas.blueprint import ModelCallRecord
from app.schemas.phase5 import (
    EvaluationCaseDraft,
    EvaluationCaseExecution,
    EvaluationCasesArtifact,
    EvaluationExecutionStatus,
    EvaluationExecutionsArtifact,
    EvaluationFailureArtifact,
    EvaluationFailureDetail,
    EvaluationJudgeResult,
    EvaluationJudgmentsArtifact,
    EvaluationRunResult,
    EvaluationScorecardArtifact,
    EvaluationSimulationEvent,
    EvaluationSimulationLog,
    EvaluationValidationReport,
    GeneratedEvaluationCase,
    ScorecardStatus,
)
from app.storage import ArtifactStore


class EvaluationWorkflow:
    """Generate, validate, execute, judge, and export one evaluation suite."""

    def __init__(
        self,
        runtime,
        *,
        generator_model_client=None,
        judge_model_client=None,
        minimum_cases: int = 20,
        generation_attempts: int | None = None,
        generation_budget: int = 40,
    ) -> None:
        if minimum_cases < 1:
            raise ValueError("minimum_cases must be at least one.")
        if generation_attempts is not None:
            generation_budget = generation_attempts
        self.runtime = runtime
        self.minimum_cases = minimum_cases
        self.generation_budget = generation_budget
        self.generation_attempts = generation_budget
        self.generator = EvaluationCaseGenerator(
            generator_model_client or runtime.model_client,
            generation_budget=generation_budget,
        )
        self.judge = EvaluationJudge(judge_model_client or runtime.model_client)

    def generate(
        self,
        output_directory: Path,
        *,
        resume: bool = False,
    ) -> EvaluationRunResult:
        store = ArtifactStore(output_directory)
        generated_path = Path(output_directory) / "generated_evals.json"
        validation_path = Path(output_directory) / "eval_validation.json"
        log_path = Path(output_directory) / "simulation_log.json"
        resume_existing = resume and all(
            path.is_file() for path in (generated_path, validation_path, log_path)
        )
        if resume_existing:
            log = store.load_json("simulation_log.json", EvaluationSimulationLog)
            existing_cases = store.load_json(
                "generated_evals.json",
                EvaluationCasesArtifact,
            )
            previous_validation = store.load_json(
                "eval_validation.json",
                EvaluationValidationReport,
            )
            if log.agent_id != self.runtime.blueprint.agent_id:
                raise ValueError("Cannot resume an evaluation for a different agent.")
            if existing_cases.agent_id != self.runtime.blueprint.agent_id:
                raise ValueError("Saved evaluation cases belong to a different agent.")
            log.generation_budget = self.generation_budget
            log.completed_at = None
            log.events.append(
                EvaluationSimulationEvent(
                    stage="generation",
                    status="resumed",
                    detail=f"Resuming after {log.generation_attempts} generation attempts.",
                )
            )
        else:
            log = EvaluationSimulationLog(
                agent_id=self.runtime.blueprint.agent_id,
                generation_budget=self.generation_budget,
                events=[
                    EvaluationSimulationEvent(
                        stage="generation",
                        status="started",
                        detail="Generating document-grounded evaluation cases.",
                    )
                ],
            )
            existing_cases = EvaluationCasesArtifact(
                agent_id=self.runtime.blueprint.agent_id,
                generator_model=str(
                    getattr(self.generator.model_client, "model_name", "unknown")
                ),
            )
            previous_validation = None
            store.save_json("simulation_log.json", log)
        authorized_tools = self.runtime.authorized_tools()
        authorized_names = {
            item.tool_name for item in authorized_tools if item.allowed
        }
        validator = EvaluationCaseValidator(
            self.runtime.ingestion,
            authorized_names,
            self.runtime.blueprint.agent_id,
        )
        _, initial_validation = validator.validate(
            [],
            minimum_required=self.minimum_cases,
        )
        initial_validation.generation_budget = self.generation_budget
        if not resume_existing:
            empty_scorecard = build_scorecard(
                log.evaluation_run_id,
                self.runtime.blueprint.agent_id,
                [],
            )
            store.save_json("generated_evals.json", existing_cases)
            store.save_json("eval_validation.json", initial_validation)
            store.save_json("agent_responses.json", EvaluationExecutionsArtifact())
            store.save_json("judge_results.json", EvaluationJudgmentsArtifact())
            store.save_json("scorecard.json", empty_scorecard)
            store.save_text("scorecard.md", scorecard_markdown(empty_scorecard))

        def persist_prompt(name: str, text: str) -> None:
            store.save_text(f"eval_generation_prompts/{name}.txt", text)
            log.generation_attempts += 1
            log.events.append(
                EvaluationSimulationEvent(
                    stage="generation_attempt",
                    status="started",
                    detail=f"Saved prompt for {name}.",
                )
            )
            store.save_json("simulation_log.json", log)

        def persist_model_calls(
            calls: list[ModelCallRecord],
            errors: list[str],
        ) -> None:
            log.model_calls = list(calls)
            log.errors = list(errors)
            store.save_json("simulation_log.json", log)

        def persist_progress(
            cases: EvaluationCasesArtifact,
            validation: EvaluationValidationReport,
            calls: list[ModelCallRecord],
            errors: list[str],
        ) -> None:
            log.generation_attempts = validation.generation_attempts
            log.generation_budget = self.generation_budget
            log.model_calls = list(calls)
            log.errors = list(errors)
            log.completed_at = None
            store.save_json("generated_evals.json", cases)
            store.save_json("eval_validation.json", validation)
            pending = build_scorecard(
                log.evaluation_run_id,
                self.runtime.blueprint.agent_id,
                [make_not_executed(case) for case in cases.cases],
            )
            store.save_json("scorecard.json", pending)
            store.save_text("scorecard.md", scorecard_markdown(pending))
            store.save_json("simulation_log.json", log)

        cases, validation, calls, prompts = self.generator.generate(
            self.runtime.ingestion,
            self.runtime.blueprint,
            authorized_tools,
            minimum_required=self.minimum_cases,
            requirements=self.runtime.requirements,
            authorized_tool_specs=[
                spec.model_dump(mode="json")
                for spec in self.runtime.registry.list_specs()
                if spec.name in authorized_names
            ],
            seed_cases=existing_cases.cases if resume_existing else None,
            starting_attempt=log.generation_attempts if resume_existing else 0,
            initial_candidate_count=(
                previous_validation.candidate_count
                if resume_existing and previous_validation is not None
                else 0
            ),
            initial_rejected=(
                previous_validation.rejected
                if resume_existing and previous_validation is not None
                else None
            ),
            initial_generation_errors=(
                log.errors if resume_existing else None
            ),
            initial_model_calls=(
                log.model_calls if resume_existing else None
            ),
            on_prompt=persist_prompt,
            on_model_calls=persist_model_calls,
            on_progress=persist_progress,
        )
        log.generation_attempts = validation.generation_attempts
        log.generation_budget = self.generation_budget
        log.model_calls = list(calls)
        store.save_json("generated_evals.json", cases)
        store.save_json("eval_validation.json", validation)
        log.events.append(
            EvaluationSimulationEvent(
                stage="generation",
                status="completed" if validation.complete else "incomplete",
                detail=(
                    f"{validation.valid_count} valid cases; minimum {validation.minimum_required}; "
                    f"missing categories: {[item.value for item in validation.missing_categories]}"
                ),
            )
        )
        log.completed_at = datetime.now(timezone.utc)
        store.save_json("simulation_log.json", log)
        pending_scorecard = build_scorecard(
            log.evaluation_run_id,
            self.runtime.blueprint.agent_id,
            [make_not_executed(case) for case in cases.cases],
        )
        store.save_json("scorecard.json", pending_scorecard)
        store.save_text("scorecard.md", scorecard_markdown(pending_scorecard))
        return EvaluationRunResult(
            cases_artifact=cases,
            validation=validation,
            scorecard=pending_scorecard,
            simulation_log=log,
        )

    def validate_existing(
        self,
        evaluation_directory: Path,
    ) -> tuple[EvaluationCasesArtifact, EvaluationValidationReport]:
        store = ArtifactStore(evaluation_directory)
        artifact = store.load_json("generated_evals.json", EvaluationCasesArtifact)
        previous_report_path = Path(evaluation_directory) / "eval_validation.json"
        previous_report = (
            store.load_json("eval_validation.json", EvaluationValidationReport)
            if previous_report_path.is_file()
            else None
        )
        drafts: list[EvaluationCaseDraft] = []
        schema_rejections = []
        for item in artifact.cases:
            try:
                drafts.append(
                    EvaluationCaseDraft.model_validate(
                        item.model_dump(exclude={"case_id"})
                    )
                )
            except ValidationError as exc:
                from app.schemas.phase5 import RejectedEvaluationCase

                schema_rejections.append(
                    RejectedEvaluationCase(
                        question=item.question,
                        category=item.category,
                        reasons=[str(exc)],
                    )
                )
        validator = EvaluationCaseValidator(
            self.runtime.ingestion,
            {
                item.tool_name
                for item in self.runtime.authorized_tools()
                if item.allowed
            },
            self.runtime.blueprint.agent_id,
        )
        validated, report = validator.validate(
            drafts,
            minimum_required=self.minimum_cases,
        )
        if previous_report is not None:
            report.candidate_count = max(
                report.candidate_count,
                previous_report.candidate_count,
            )
            report.generation_errors = list(previous_report.generation_errors)
            report.rejected = list(previous_report.rejected)
            report.complete = report.complete and previous_report.complete
        if schema_rejections:
            report.rejected.extend(schema_rejections)
            report.candidate_count += len(schema_rejections)
            report.valid_count = len(validated)
            report.complete = report.complete and not schema_rejections
        refreshed = EvaluationCasesArtifact(
            agent_id=artifact.agent_id,
            generator_model=artifact.generator_model,
            cases=validated,
            generated_at=artifact.generated_at,
        )
        store.save_json("generated_evals.json", refreshed)
        store.save_json("eval_validation.json", report)
        return refreshed, report

    def run_generated(
        self,
        evaluation_directory: Path,
        *,
        resume: bool = False,
    ) -> EvaluationRunResult:
        store = ArtifactStore(evaluation_directory)
        cases_artifact, validation = self.validate_existing(evaluation_directory)
        log_path = Path(evaluation_directory) / "simulation_log.json"
        if log_path.is_file():
            log = store.load_json("simulation_log.json", EvaluationSimulationLog)
        else:
            log = EvaluationSimulationLog(agent_id=self.runtime.blueprint.agent_id)
        log.completed_at = None
        log.events.append(
            EvaluationSimulationEvent(
                stage="execution",
                status="started",
                detail=f"Executing {len(cases_artifact.cases)} validated cases.",
            )
        )
        cases = cases_artifact.cases
        execution_path = Path(evaluation_directory) / "agent_responses.json"
        judgment_path = Path(evaluation_directory) / "judge_results.json"
        saved_execution_by_id: dict[str, EvaluationCaseExecution] = {}
        judgments: list[EvaluationJudgeResult] = []
        if resume and execution_path.is_file() and judgment_path.is_file():
            saved_executions = store.load_json(
                "agent_responses.json",
                EvaluationExecutionsArtifact,
            )
            saved_judgments = store.load_json(
                "judge_results.json",
                EvaluationJudgmentsArtifact,
            )
            saved_execution_by_id = {
                item.case_id: item for item in saved_executions.executions
            }
            judgments = list(saved_judgments.judgments)
        executions = [
            saved_execution_by_id.get(
                case.case_id,
                EvaluationCaseExecution(
                    case_id=case.case_id,
                    execution_status=EvaluationExecutionStatus.NOT_EXECUTED,
                ),
            )
            for case in cases
        ]
        score_items = [make_not_executed(case) for case in cases]
        scorecard = build_scorecard(
            log.evaluation_run_id,
            self.runtime.blueprint.agent_id,
            score_items,
        )
        execution_artifact = EvaluationExecutionsArtifact(executions=executions)
        judgment_artifact = EvaluationJudgmentsArtifact(judgments=judgments)
        self._persist_running_state(
            store,
            execution_artifact,
            judgment_artifact,
            scorecard,
            log,
        )
        if saved_execution_by_id:
            scorecard = self.rescore_persisted(evaluation_directory)
            score_items = list(scorecard.cases)
            self._persist_running_state(
                store,
                execution_artifact,
                judgment_artifact,
                scorecard,
                log,
            )

        evidence_by_id = {
            record.evidence_id: record for record in self.runtime.ingestion.evidence
        }
        for index, case in enumerate(cases):
            if (
                executions[index].execution_status
                != EvaluationExecutionStatus.NOT_EXECUTED
                and any(item.case_id == case.case_id for item in judgments)
            ):
                continue
            started = time.perf_counter()
            retrieved: list[dict[str, object]] = []
            try:
                retrieved = self.runtime.evidence_for(case.question)
                response = self.runtime.run(case.question)
                execution = EvaluationCaseExecution(
                    case_id=case.case_id,
                    execution_status=EvaluationExecutionStatus.COMPLETED,
                    response=response,
                    retrieved_evidence=retrieved,
                    latency_ms=(time.perf_counter() - started) * 1000,
                )
                judge_result, score_item = self.judge.judge(
                    case,
                    execution,
                    evidence_by_id,
                    log.model_calls,
                )
                judgments.append(judge_result)
                score_items[index] = score_item
                event_status = score_item.status.value
                event_detail = (
                    f"{case.case_id}: {score_item.status.value}; "
                    f"latency_ms={execution.latency_ms:.1f}"
                )
            except (OSError, RuntimeError, TimeoutError, ValueError) as exc:
                error = f"{type(exc).__name__}: {exc}"
                execution = EvaluationCaseExecution(
                    case_id=case.case_id,
                    execution_status=EvaluationExecutionStatus.ERROR,
                    retrieved_evidence=retrieved,
                    latency_ms=(time.perf_counter() - started) * 1000,
                    error=error,
                )
                judge_result = EvaluationJudgeResult(
                    case_id=case.case_id,
                    judge_status="evaluation_error",
                    error=error,
                )
                judgments.append(judge_result)
                score_items[index] = make_execution_error(case, error)
                event_status = "error"
                event_detail = f"{case.case_id}: {error}"

            executions[index] = execution
            execution_artifact.executions = executions
            judgment_artifact.judgments = judgments
            scorecard = build_scorecard(
                log.evaluation_run_id,
                self.runtime.blueprint.agent_id,
                score_items,
            )
            log.events.append(
                EvaluationSimulationEvent(
                    stage="case_execution_and_judgment",
                    status=event_status,
                    detail=event_detail,
                )
            )
            self._persist_running_state(
                store,
                execution_artifact,
                judgment_artifact,
                scorecard,
                log,
            )

        log.events.append(
            EvaluationSimulationEvent(
                stage="suite",
                status="completed" if validation.complete else "incomplete",
                detail=(
                    f"Executed {len(cases)} valid cases; coverage complete={validation.complete}."
                ),
            )
        )
        log.completed_at = datetime.now(timezone.utc)
        self._persist_running_state(
            store,
            execution_artifact,
            judgment_artifact,
            scorecard,
            log,
        )
        scorecard = self.rescore_persisted(evaluation_directory)
        self._persist_running_state(
            store,
            execution_artifact,
            judgment_artifact,
            scorecard,
            log,
        )
        return EvaluationRunResult(
            cases_artifact=cases_artifact,
            validation=validation,
            scorecard=scorecard,
            simulation_log=log,
        )

    def rescore_persisted(self, evaluation_directory: Path) -> EvaluationScorecardArtifact:
        """Rebuild the scorecard from the saved cases, executions, and judgments."""

        store = ArtifactStore(evaluation_directory)
        cases = store.load_json("generated_evals.json", EvaluationCasesArtifact)
        executions = store.load_json(
            "agent_responses.json",
            EvaluationExecutionsArtifact,
        )
        judgments = store.load_json(
            "judge_results.json",
            EvaluationJudgmentsArtifact,
        )
        log = store.load_json("simulation_log.json", EvaluationSimulationLog)
        execution_by_id = {item.case_id: item for item in executions.executions}
        judgment_by_id = {item.case_id: item for item in judgments.judgments}
        evidence_by_id = {
            record.evidence_id: record for record in self.runtime.ingestion.evidence
        }
        items = []
        for case in cases.cases:
            execution = execution_by_id.get(case.case_id)
            if (
                execution is None
                or execution.execution_status == EvaluationExecutionStatus.NOT_EXECUTED
            ):
                items.append(make_not_executed(case))
                continue
            if (
                execution.execution_status != EvaluationExecutionStatus.COMPLETED
                or execution.response is None
            ):
                items.append(
                    make_execution_error(
                        case,
                        execution.error or "Agent execution did not complete.",
                    )
                )
                continue
            judgment = judgment_by_id.get(case.case_id)
            if (
                judgment is None
                or judgment.judge_status != "judged"
                or judgment.response is None
            ):
                items.append(
                    make_execution_error(
                        case,
                        judgment.error
                        if judgment is not None and judgment.error
                        else "A completed semantic judgment is missing.",
                    )
                )
                continue
            retrieved = {
                str(record.get("evidence_id")): record
                for record in execution.retrieved_evidence
                if isinstance(record.get("evidence_id"), str)
            }
            verdict_error = EvaluationJudge.validate_verdict_evidence(
                judgment.response,
                retrieved,
                case,
            )
            if verdict_error:
                judgment.judge_status = "evaluation_error"
                judgment.error = verdict_error
                items.append(make_execution_error(case, verdict_error))
                continue
            _, item = EvaluationJudge.score(
                case,
                execution.response,
                judgment.response,
                evidence_by_id,
                {
                    str(record.get("evidence_id"))
                    for record in execution.retrieved_evidence
                    if isinstance(record.get("evidence_id"), str)
                },
            )
            items.append(item)
        store.save_json("judge_results.json", judgments)
        scorecard = build_scorecard(
            log.evaluation_run_id,
            self.runtime.blueprint.agent_id,
            items,
        )
        store.save_json("scorecard.json", scorecard)
        store.save_text("scorecard.md", scorecard_markdown(scorecard))
        return scorecard

    def run_full(
        self,
        output_directory: Path,
        *,
        resume: bool = False,
    ) -> EvaluationRunResult:
        self.generate(output_directory, resume=resume)
        return self.run_generated(output_directory, resume=resume)

    @staticmethod
    def failures(evaluation_directory: Path):
        store = ArtifactStore(evaluation_directory)
        scorecard = store.load_json(
            "scorecard.json",
            EvaluationScorecardArtifact,
        )
        cases = store.load_json("generated_evals.json", EvaluationCasesArtifact)
        executions = store.load_json("agent_responses.json", EvaluationExecutionsArtifact)
        judgments = store.load_json("judge_results.json", EvaluationJudgmentsArtifact)
        case_by_id = {item.case_id: item for item in cases.cases}
        execution_by_id = {item.case_id: item for item in executions.executions}
        judgment_by_id = {item.case_id: item for item in judgments.judgments}
        return EvaluationFailureArtifact(
            failures=[
                EvaluationFailureDetail(
                    case=case_by_id[item.case_id],
                    scorecard=item,
                    execution=execution_by_id.get(item.case_id),
                    judgment=judgment_by_id.get(item.case_id),
                )
                for item in scorecard.cases
                if item.status != ScorecardStatus.PASSED
                and item.case_id in case_by_id
            ]
        )

    @staticmethod
    def export_scorecard(
        evaluation_directory: Path,
        output_directory: Path,
    ) -> tuple[Path, Path]:
        source = ArtifactStore(evaluation_directory)
        scorecard = source.load_json("scorecard.json", EvaluationScorecardArtifact)
        markdown = source.load_text("scorecard.md")
        destination = ArtifactStore(output_directory)
        return (
            destination.save_json("scorecard.json", scorecard),
            destination.save_text("scorecard.md", markdown),
        )

    @staticmethod
    def _persist_running_state(
        store: ArtifactStore,
        executions: EvaluationExecutionsArtifact,
        judgments: EvaluationJudgmentsArtifact,
        scorecard: EvaluationScorecardArtifact,
        log: EvaluationSimulationLog,
    ) -> None:
        store.save_json("agent_responses.json", executions)
        store.save_json("judge_results.json", judgments)
        store.save_json("scorecard.json", scorecard)
        store.save_text("scorecard.md", scorecard_markdown(scorecard))
        store.save_json("simulation_log.json", log)
