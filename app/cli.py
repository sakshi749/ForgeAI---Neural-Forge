"""Command-line entry point for ForgeAI evidence, blueprint, and runtime workflows.

Run from the project root:

    python -m app config
    python -m app check
    python -m app tools
    python -m app blueprint --help
"""

import argparse
import json
import sys
from pathlib import Path

from app import __version__
from app.config import Settings, get_settings
from app.evaluation import EvaluationWorkflow
from app.factory import BlueprintWorkflow
from app.ingestion import (
    export_ingestion_artifacts,
    extract_folder,
    ingest_directory,
    write_ingestion_artifacts,
)
from app.llm.ollama_client import (
    OllamaConnectionError,
    OllamaModelClient,
    fetch_installed_models,
)
from app.logging_config import configure_logging, get_logger
from app.retrieval import HybridRetriever, SentenceTransformerEmbeddings
from app.schemas import AgentBlueprint, AgentRequirements, BlueprintValidation, GroundabilityMatrix
from app.schemas.runtime import AgentRunResult
from app.runner import AgentRuntime
from app.storage import ArtifactStore
from app.tools import build_registry

_EVALUATION_NUM_PREDICT = 2048
_EVALUATION_GENERATION_TEMPERATURE = 0.7


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app",
        description="ForgeAI configuration, evidence, blueprint, and agent runtime commands.",
    )
    parser.add_argument("--version", action="version", version=f"ForgeAI {__version__}")
    subcommands = parser.add_subparsers(dest="command", required=True)

    config = subcommands.add_parser("config", help="Print the active configuration.")
    config.set_defaults(handler=command_config)

    check = subcommands.add_parser(
        "check",
        help="Check that Ollama is running and the configured model is installed.",
    )
    check.set_defaults(handler=command_check)

    tools = subcommands.add_parser("tools", help="List tools in the registry.")
    tools.set_defaults(handler=command_tools)

    inspect = subcommands.add_parser("inspect", help="Inspect files in a document folder.")
    inspect.add_argument("--input-dir", type=Path, required=True)
    inspect.set_defaults(handler=command_inspect)

    ingest = subcommands.add_parser("ingest", help="Extract documents and export provenance artifacts.")
    ingest.add_argument("--input-dir", type=Path, required=True)
    ingest.add_argument("--output-dir", type=Path, default=None)
    ingest.set_defaults(handler=command_ingest)

    index = subcommands.add_parser("index", help="Build FAISS and BM25 indexes from an ingestion bundle.")
    index.add_argument("--ingestion-dir", type=Path, default=None)
    index.add_argument("--index-dir", type=Path, default=None)
    index.set_defaults(handler=command_index)

    search = subcommands.add_parser("search", help="Search a saved hybrid evidence index.")
    search.add_argument("--index-dir", type=Path, default=None)
    search.add_argument("--query", required=True)
    search.add_argument("--top-k", type=int, default=None)
    search.set_defaults(handler=command_search)

    export = subcommands.add_parser("export", help="Export Evidence Passport artifacts from an ingestion bundle.")
    export.add_argument("--ingestion-dir", type=Path, required=True)
    export.add_argument("--output-dir", type=Path, default=None)
    export.set_defaults(handler=command_export)

    blueprint = subcommands.add_parser(
        "blueprint",
        help="Inspect documents, interview the requester, assess grounding, and generate a blueprint.",
    )
    brief_group = blueprint.add_mutually_exclusive_group(required=True)
    brief_group.add_argument("--brief", help="One-paragraph user brief.")
    brief_group.add_argument("--brief-file", type=Path, help="UTF-8 file containing the user brief.")
    blueprint.add_argument("--input-dir", type=Path, required=True)
    blueprint.add_argument("--output-dir", type=Path, default=None)
    blueprint.add_argument(
        "--mode",
        choices=("interactive", "unattended"),
        default="interactive",
        help="Interactive clarification or conservative non-blocking defaults.",
    )
    blueprint.set_defaults(handler=command_blueprint)

    requirements = subcommands.add_parser(
        "requirements",
        help="Inspect requirements from a blueprint run.",
    )
    requirements.add_argument("--artifact-dir", type=Path, default=None)
    requirements.set_defaults(handler=command_requirements)

    groundability = subcommands.add_parser(
        "groundability",
        help="Inspect capability support assessments from a blueprint run.",
    )
    groundability.add_argument("--artifact-dir", type=Path, default=None)
    groundability.set_defaults(handler=command_groundability)

    agent_export = subcommands.add_parser(
        "agent-export",
        help="Export a validated declarative agent definition to another folder.",
    )
    agent_export.add_argument("--artifact-dir", type=Path, required=True)
    agent_export.add_argument("--output-dir", type=Path, required=True)
    agent_export.set_defaults(handler=command_agent_export)

    run_agent = subcommands.add_parser(
        "run-agent",
        help="Run one grounded question against a generated agent bundle.",
    )
    run_agent.add_argument("--agent-dir", type=Path, required=True)
    run_agent.add_argument("--question", required=True)
    run_agent.set_defaults(handler=command_run_agent)

    chat_agent = subcommands.add_parser(
        "chat-agent",
        help="Start an interactive session with a generated agent bundle.",
    )
    chat_agent.add_argument("--agent-dir", type=Path, required=True)
    chat_agent.set_defaults(handler=command_chat_agent)

    authorized_tools = subcommands.add_parser(
        "authorized-tools",
        help="Inspect tools authorized by a generated agent bundle.",
    )
    authorized_tools.add_argument("--agent-dir", type=Path, required=True)
    authorized_tools.set_defaults(handler=command_authorized_tools)

    evidence = subcommands.add_parser(
        "agent-evidence",
        help="Retrieve and inspect evidence passages for an agent question.",
    )
    evidence.add_argument("--agent-dir", type=Path, required=True)
    evidence.add_argument("--query", required=True)
    evidence.add_argument("--top-k", type=int, default=None)
    evidence.set_defaults(handler=command_agent_evidence)

    traces = subcommands.add_parser(
        "agent-traces",
        help="Inspect saved tool/model execution traces from agent runs.",
    )
    traces.add_argument("--artifact-dir", type=Path, required=True)
    traces.add_argument("--run-id", default=None)
    traces.set_defaults(handler=command_agent_traces)

    eval_generate = subcommands.add_parser(
        "eval-generate",
        help="Generate and validate at least 20 document-grounded evaluation cases.",
    )
    eval_generate.add_argument("--agent-dir", type=Path, required=True)
    eval_generate.add_argument("--output-dir", type=Path, required=True)
    eval_generate.add_argument("--min-cases", type=_minimum_evaluation_cases, default=20)
    eval_generate.add_argument("--generation-budget", type=_bounded_generation_budget, default=40)
    eval_generate.add_argument(
        "--resume",
        action="store_true",
        help="Continue generation from saved cases and prompt/model-call history.",
    )
    eval_generate.add_argument(
        "--generation-attempts",
        type=_bounded_generation_attempts,
        default=None,
        help="Legacy alias for a generation-call budget (1-5).",
    )
    eval_generate.set_defaults(handler=command_eval_generate)

    eval_validate = subcommands.add_parser(
        "eval-validate",
        help="Revalidate generated evaluation cases against source evidence and authorized tools.",
    )
    eval_validate.add_argument("--agent-dir", type=Path, required=True)
    eval_validate.add_argument("--evaluation-dir", type=Path, required=True)
    eval_validate.add_argument("--min-cases", type=_minimum_evaluation_cases, default=20)
    eval_validate.set_defaults(handler=command_eval_validate)

    eval_run = subcommands.add_parser(
        "eval-run",
        help="Generate, validate, execute, judge, and score a full evaluation suite.",
    )
    eval_run.add_argument("--agent-dir", type=Path, required=True)
    eval_run.add_argument("--evaluation-dir", type=Path, required=True)
    eval_run.add_argument("--min-cases", type=_minimum_evaluation_cases, default=20)
    eval_run.add_argument("--generation-budget", type=_bounded_generation_budget, default=40)
    eval_run.add_argument(
        "--resume",
        action="store_true",
        help="Continue saved generation and execution state in the evaluation directory.",
    )
    eval_run.add_argument(
        "--generation-attempts",
        type=_bounded_generation_attempts,
        default=None,
        help="Legacy alias for a generation-call budget (1-5).",
    )
    eval_run.add_argument("--judge-model", default=None)
    eval_run.set_defaults(handler=command_eval_run)

    eval_failures = subcommands.add_parser(
        "eval-failures",
        help="Inspect failed, errored, and unexecuted evaluation cases.",
    )
    eval_failures.add_argument("--evaluation-dir", type=Path, required=True)
    eval_failures.add_argument("--case-id", default=None)
    eval_failures.set_defaults(handler=command_eval_failures)

    eval_export = subcommands.add_parser(
        "eval-export",
        help="Copy a JSON and Markdown evaluation scorecard to an export directory.",
    )
    eval_export.add_argument("--evaluation-dir", type=Path, required=True)
    eval_export.add_argument("--output-dir", type=Path, required=True)
    eval_export.set_defaults(handler=command_eval_export)
    return parser


def _minimum_evaluation_cases(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if parsed < 20:
        raise argparse.ArgumentTypeError("Phase 5 requires at least 20 valid cases")
    return parsed


def _bounded_generation_attempts(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if not 1 <= parsed <= 5:
        raise argparse.ArgumentTypeError("must be between 1 and 5")
    return parsed


def _bounded_generation_budget(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if not 1 <= parsed <= 100:
        raise argparse.ArgumentTypeError("must be between 1 and 100")
    return parsed


def command_config(_args: argparse.Namespace) -> int:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_dir)
    print(f"ForgeAI {__version__}")
    print(f"model: {settings.model_name}")
    print(f"ollama_base_url: {settings.ollama_base_url}")
    print(f"temperature: {settings.temperature}")
    print(f"request_timeout_seconds: {settings.request_timeout_seconds}")
    print(f"log_level: {settings.log_level}")
    print(f"log_dir: {settings.log_dir}")
    print(f"artifacts_dir: {settings.artifacts_dir}")
    print(f"embedding_model: {settings.embedding_model}")
    print(f"chunk_size: {settings.chunk_size}")
    print(f"chunk_overlap: {settings.chunk_overlap}")
    print(f"retrieval_top_k: {settings.retrieval_top_k}")
    print(f"retrieval_rrf_k: {settings.retrieval_rrf_k}")
    return 0


def command_check(_args: argparse.Namespace) -> int:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_dir)
    logger = get_logger("cli")
    try:
        names = fetch_installed_models(
            settings.ollama_base_url,
            timeout=min(settings.request_timeout_seconds, 10.0),
        )
    except OllamaConnectionError as exc:
        logger.error("%s", exc)
        print(str(exc))
        return 1

    if settings.model_name in names:
        print(f"Ollama is reachable. Model '{settings.model_name}' is installed.")
        return 0

    print(f"Ollama is reachable, but model '{settings.model_name}' is not installed.")
    installed = ", ".join(names) if names else "(none)"
    print(f"Installed models: {installed}")
    print("Set FORGEAI_MODEL to one of those names, or run: ollama pull " + settings.model_name)
    return 1


def command_tools(_args: argparse.Namespace) -> int:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_dir)
    registry = build_registry()
    specs = registry.list_specs()
    if not specs:
        print("No tools are registered yet.")
        print("Later phases register tools through app.tools.ToolRegistry.")
        return 0
    for spec in specs:
        print(f"{spec.name}: {spec.description}")
    return 0


def command_inspect(args: argparse.Namespace) -> int:
    documents, warnings = extract_folder(args.input_dir)
    print(f"Documents found: {len(documents)}")
    for document in documents:
        print(
            f"{document.filename}: {document.file_type or '(no extension)'} "
            f"[{document.extraction_status}] ({len(document.extracted_text)} extracted characters)"
        )
        for warning in document.warnings:
            print(f"  {warning.severity}: {warning.code}: {warning.message}")
    if not documents:
        print("The folder is empty.")
    if warnings and not documents:
        for warning in warnings:
            print(f"warning: {warning.code}: {warning.message}")
    return 0


def command_ingest(args: argparse.Namespace) -> int:
    settings = get_settings()
    result = ingest_directory(args.input_dir, settings=settings)
    output_directory = args.output_dir or settings.artifacts_dir / "ingestion"
    written = write_ingestion_artifacts(
        result,
        output_directory,
        embedding_model=settings.embedding_model,
        top_k=settings.retrieval_top_k,
        rrf_k=settings.retrieval_rrf_k,
        semantic_weight=settings.semantic_weight,
        bm25_weight=settings.bm25_weight,
    )
    print(
        f"Ingested {len(result.documents)} files into {len(result.evidence)} evidence chunks."
    )
    for path in written:
        print(path)
    return 0


def command_index(args: argparse.Namespace) -> int:
    settings = get_settings()
    ingestion_directory = args.ingestion_dir or settings.artifacts_dir / "ingestion"
    index_directory = args.index_dir or ingestion_directory
    data_path = ingestion_directory / "ingestion_data.json"
    if not data_path.is_file():
        raise FileNotFoundError(f"Ingestion bundle not found: {data_path}")
    payload = json.loads(data_path.read_text(encoding="utf-8"))
    from app.ingestion.models import EvidenceRecord

    records = [EvidenceRecord.model_validate(item) for item in payload["evidence"]]
    retriever = HybridRetriever(
        SentenceTransformerEmbeddings(settings.embedding_model),
        top_k=settings.retrieval_top_k,
        rrf_k=settings.retrieval_rrf_k,
        semantic_weight=settings.semantic_weight,
        bm25_weight=settings.bm25_weight,
        chunk_size=payload["chunk_size"],
        chunk_overlap=payload["chunk_overlap"],
    )
    retriever.build(records)
    retriever.save(index_directory)
    print(
        f"Built retrieval indexes for {len(retriever.records)} evidence chunks in {index_directory}."
    )
    return 0


def command_search(args: argparse.Namespace) -> int:
    settings = get_settings()
    index_directory = args.index_dir or settings.artifacts_dir / "ingestion"
    retriever = HybridRetriever.load(index_directory)
    results = retriever.search(args.query, top_k=args.top_k)
    print(json.dumps([result.to_dict() for result in results], indent=2, ensure_ascii=False))
    return 0


def command_export(args: argparse.Namespace) -> int:
    settings = get_settings()
    written = export_ingestion_artifacts(
        args.ingestion_dir,
        args.output_dir,
        settings=settings,
    )
    for path in written:
        print(path)
    return 0


def command_blueprint(args: argparse.Namespace) -> int:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_dir)
    if args.brief_file is not None:
        with args.brief_file.open("r", encoding="utf-8", newline="") as source:
            brief = source.read()
    else:
        brief = args.brief
    output_directory = args.output_dir or settings.artifacts_dir / "blueprint"
    result = BlueprintWorkflow(
        OllamaModelClient(settings),
        settings=settings,
    ).run(
        brief,
        args.input_dir,
        output_directory,
        mode=args.mode,
    )
    print(f"Inspected {len(result.ingestion.documents)} documents.")
    print(
        f"Groundability: {sum(item.support_status.value == 'SUPPORTED' for item in result.matrix.assessments)} "
        f"supported; {sum(item.support_status.value != 'SUPPORTED' for item in result.matrix.assessments)} "
        "partial or unsupported."
    )
    print(f"Blueprint validation passed: {result.validation.passed}")
    print(f"Artifacts: {result.artifact_directory.resolve()}")
    if not result.validation.passed:
        for issue in result.validation.issues:
            print(f"{issue.severity}: {issue.code}: {issue.message}")
        return 1
    print(f"Agent definition: {result.artifact_directory / 'agent_definition.yaml'}")
    return 0


def command_requirements(args: argparse.Namespace) -> int:
    settings = get_settings()
    artifact_directory = args.artifact_dir or settings.artifacts_dir / "blueprint"
    store = ArtifactStore(artifact_directory)
    requirements = store.load_json("requirements.json", AgentRequirements)
    print(json.dumps(requirements.model_dump(mode="json"), indent=2, ensure_ascii=False))
    return 0


def command_groundability(args: argparse.Namespace) -> int:
    settings = get_settings()
    artifact_directory = args.artifact_dir or settings.artifacts_dir / "blueprint"
    store = ArtifactStore(artifact_directory)
    matrix = store.load_json("groundability_matrix.json", GroundabilityMatrix)
    print(json.dumps(matrix.model_dump(mode="json"), indent=2, ensure_ascii=False))
    return 0


def command_agent_export(args: argparse.Namespace) -> int:
    source = ArtifactStore(args.artifact_dir)
    validation = source.load_json("blueprint_validation.json", BlueprintValidation)
    if not validation.passed:
        raise ValueError("The blueprint did not pass validation and cannot be exported.")
    blueprint = source.load_yaml("agent_definition.yaml", AgentBlueprint)
    destination = ArtifactStore(args.output_dir)
    written = destination.save_yaml("agent_definition.yaml", blueprint)
    print(written)
    return 0


def _save_runtime_result(runtime: AgentRuntime, result: AgentRunResult) -> Path:
    store = ArtifactStore(runtime.artifact_directory)
    return store.save_json(f"runtime/{result.run_id}.json", result)


def command_run_agent(args: argparse.Namespace) -> int:
    runtime = AgentRuntime.load(args.agent_dir)
    result = runtime.run(args.question)
    saved = _save_runtime_result(runtime, result)
    print(result.formatted_output)
    print(f"Support status: {result.support_status.value}; refused: {result.refused}")
    print(f"Execution trace: {saved}")
    return 0 if result.output_contract_valid else 1


def command_chat_agent(args: argparse.Namespace) -> int:
    runtime = AgentRuntime.load(args.agent_dir)
    print("Chat started. Enter /exit to stop.")
    while True:
        try:
            question = input("You> ").strip()
        except EOFError:
            print()
            return 0
        if question.casefold() in {"/exit", "/quit"}:
            return 0
        if not question:
            continue
        result = runtime.run(question)
        saved = _save_runtime_result(runtime, result)
        print(f"Agent> {result.formatted_output}")
        print(f"[{result.support_status.value}; trace: {saved}]")


def command_authorized_tools(args: argparse.Namespace) -> int:
    runtime = AgentRuntime.load(args.agent_dir)
    print(
        json.dumps(
            [item.model_dump(mode="json") for item in runtime.authorized_tools()],
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def command_agent_evidence(args: argparse.Namespace) -> int:
    runtime = AgentRuntime.load(args.agent_dir)
    print(
        json.dumps(
            runtime.evidence_for(args.query, top_k=args.top_k),
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def command_agent_traces(args: argparse.Namespace) -> int:
    store = ArtifactStore(args.artifact_dir)
    if args.run_id:
        result = store.load_json(
            f"runtime/{args.run_id}.json",
            AgentRunResult,
        )
        print(json.dumps(result.model_dump(mode="json"), indent=2, ensure_ascii=False))
        return 0
    files = [
        path
        for path in store.list_artifacts("runtime")
        if path.endswith(".json")
    ]
    if not files:
        print("No saved agent execution traces.")
        return 0
    for path in files:
        print(path)
    return 0


def command_eval_generate(args: argparse.Namespace) -> int:
    runtime = _load_evaluation_runtime(args.agent_dir)
    generator_client = _load_evaluation_generator_client()
    workflow = EvaluationWorkflow(
        runtime,
        generator_model_client=generator_client,
        minimum_cases=args.min_cases,
        generation_budget=args.generation_attempts or args.generation_budget,
    )
    result = workflow.generate(args.output_dir, resume=args.resume)
    print(
        json.dumps(
            {
                "valid_cases": result.validation.valid_count,
                "candidate_count": result.validation.candidate_count,
                "generation_attempts": result.validation.generation_attempts,
                "generation_budget": result.validation.generation_budget,
                "minimum_required": result.validation.minimum_required,
                "complete": result.validation.complete,
                "missing_categories": [
                    item.value for item in result.validation.missing_categories
                ],
                "evaluation_dir": str(args.output_dir.resolve()),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0 if result.validation.complete else 1


def command_eval_validate(args: argparse.Namespace) -> int:
    runtime = _load_evaluation_runtime(args.agent_dir)
    workflow = EvaluationWorkflow(runtime, minimum_cases=args.min_cases)
    _cases, report = workflow.validate_existing(args.evaluation_dir)
    print(json.dumps(report.model_dump(mode="json"), indent=2, ensure_ascii=False))
    return 0 if report.complete else 1


def command_eval_run(args: argparse.Namespace) -> int:
    runtime = _load_evaluation_runtime(args.agent_dir)
    generator_client = _load_evaluation_generator_client()
    judge_client = None
    if args.judge_model:
        judge_model = args.judge_model.strip()
        if not judge_model:
            raise ValueError("--judge-model cannot be blank.")
        judge_settings = get_settings().model_copy(update={"model_name": judge_model})
        judge_client = OllamaModelClient(
            judge_settings,
            num_predict=_EVALUATION_NUM_PREDICT,
        )
    workflow = EvaluationWorkflow(
        runtime,
        generator_model_client=generator_client,
        judge_model_client=judge_client,
        minimum_cases=args.min_cases,
        generation_budget=args.generation_attempts or args.generation_budget,
    )
    result = workflow.run_full(args.evaluation_dir, resume=args.resume)
    summary = result.scorecard.summary
    print(
        json.dumps(
            {
                "evaluation_run_id": result.scorecard.evaluation_run_id,
                "valid_cases": result.validation.valid_count,
                "candidate_count": result.validation.candidate_count,
                "generation_attempts": result.validation.generation_attempts,
                "generation_budget": result.validation.generation_budget,
                "coverage_complete": result.validation.complete,
                "passed": summary.passed_count,
                "failed": summary.failed_count,
                "evaluation_errors": summary.evaluation_error_count,
                "not_executed": summary.not_executed_count,
                "pass_rate": summary.pass_rate,
                "mean_judged_score": summary.mean_judged_score,
                "evaluation_dir": str(args.evaluation_dir.resolve()),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 1 if not result.validation.complete or summary.evaluation_error_count else 0


def _load_evaluation_runtime(agent_directory: Path) -> AgentRuntime:
    settings = get_settings()
    model_client = OllamaModelClient(
        settings,
        num_predict=_EVALUATION_NUM_PREDICT,
    )
    return AgentRuntime.load(
        agent_directory,
        model_client=model_client,
        settings=settings,
    )


def _load_evaluation_generator_client() -> OllamaModelClient:
    settings = get_settings().model_copy(
        update={"temperature": _EVALUATION_GENERATION_TEMPERATURE}
    )
    return OllamaModelClient(
        settings,
        num_predict=_EVALUATION_NUM_PREDICT,
    )


def command_eval_failures(args: argparse.Namespace) -> int:
    report = EvaluationWorkflow.failures(args.evaluation_dir)
    failures = report.failures
    if args.case_id:
        failures = [item for item in failures if item.case.case_id == args.case_id]
        if not failures:
            raise ValueError(f"No failure or non-pass record found for case ID {args.case_id}.")
    if not failures:
        print("No failed, errored, or unexecuted evaluation cases.")
        return 0
    print(
        json.dumps(
            [item.model_dump(mode="json") for item in failures],
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def command_eval_export(args: argparse.Namespace) -> int:
    paths = EvaluationWorkflow.export_scorecard(
        args.evaluation_dir,
        args.output_dir,
    )
    for path in paths:
        print(path)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and run the selected command. Returns a process exit code."""

    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
