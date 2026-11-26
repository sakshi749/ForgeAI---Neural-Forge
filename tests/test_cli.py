"""Tests for the command-line entry point."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from app.schemas.blueprint import (
    AgentBlueprint,
    BlueprintValidation,
    EmbeddingConfiguration,
    GenerationParameters,
    GroundabilityMatrix,
    OutputContract,
    RetrievalConfiguration,
)
from app.schemas.intake import AgentRequirements
from app.schemas.blueprint import CapabilitySupportStatus
from app.schemas.runtime import AgentRunResult, CitationValidation
from app.storage import ArtifactStore
from app.cli import main


def test_config_prints_default_model(capsys: pytest.CaptureFixture[str], tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("FORGEAI_LOG_DIR", str(tmp_path / "logs"))
    exit_code = main(["config"])
    captured = capsys.readouterr()
    assert exit_code == 0
    assert "model: qwen2.5:3b" in captured.out
    assert "ollama_base_url: http://127.0.0.1:11434" in captured.out


def test_tools_reports_empty_registry(capsys: pytest.CaptureFixture[str], tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("FORGEAI_LOG_DIR", str(tmp_path / "logs"))
    exit_code = main(["tools"])
    captured = capsys.readouterr()
    assert exit_code == 0
    assert "No tools are registered yet." in captured.out


def test_check_succeeds_when_model_is_installed(
    capsys: pytest.CaptureFixture[str],
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FORGEAI_LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setattr(
        "app.cli.fetch_installed_models",
        lambda base_url, timeout: ["qwen2.5:3b"],
    )
    exit_code = main(["check"])
    captured = capsys.readouterr()
    assert exit_code == 0
    assert "is installed" in captured.out


def test_check_fails_when_ollama_is_down(
    capsys: pytest.CaptureFixture[str],
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FORGEAI_LOG_DIR", str(tmp_path / "logs"))

    def _down(base_url: str, timeout: float) -> list[str]:
        from app.llm.ollama_client import OllamaConnectionError

        raise OllamaConnectionError(f"Could not reach Ollama at {base_url}.")

    monkeypatch.setattr("app.cli.fetch_installed_models", _down)
    exit_code = main(["check"])
    captured = capsys.readouterr()
    assert exit_code == 1
    assert "Could not reach Ollama" in captured.out


def test_help_lists_commands(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as caught:
        main(["--help"])
    assert caught.value.code == 0
    captured = capsys.readouterr()
    assert "config" in captured.out
    assert "check" in captured.out
    assert "tools" in captured.out
    assert "blueprint" in captured.out
    assert "groundability" in captured.out
    assert "run-agent" in captured.out
    assert "chat-agent" in captured.out
    assert "authorized-tools" in captured.out
    assert "eval-run" in captured.out
    assert "eval-failures" in captured.out


def test_evaluation_cli_enforces_twenty_case_minimum() -> None:
    with pytest.raises(SystemExit) as caught:
        main(
            [
                "eval-run",
                "--agent-dir",
                "agent",
                "--evaluation-dir",
                "evaluation",
                "--min-cases",
                "19",
            ]
        )
    assert caught.value.code == 2


def test_blueprint_cli_forwards_brief_and_unattended_mode(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_call: dict[str, object] = {}

    class FakeWorkflow:
        def __init__(self, _client, *, settings) -> None:
            captured_call["settings"] = settings

        def run(self, brief, input_dir, output_dir, *, mode):
            captured_call.update(
                brief=brief,
                input_dir=input_dir,
                output_dir=output_dir,
                mode=mode,
            )
            return SimpleNamespace(
                ingestion=SimpleNamespace(documents=[]),
                matrix=SimpleNamespace(assessments=[]),
                validation=SimpleNamespace(passed=True, issues=[]),
                artifact_directory=output_dir,
            )

    monkeypatch.setattr("app.cli.BlueprintWorkflow", FakeWorkflow)
    monkeypatch.setattr("app.cli.OllamaModelClient", lambda _settings: object())
    docs = tmp_path / "documents"
    docs.mkdir()
    output = tmp_path / "blueprint"
    exit_code = main(
        [
            "blueprint",
            "--brief",
            "Build a grounded notes assistant.",
            "--input-dir",
            str(docs),
            "--mode",
            "unattended",
            "--output-dir",
            str(output),
        ]
    )
    assert exit_code == 0
    assert captured_call["brief"] == "Build a grounded notes assistant."
    assert captured_call["input_dir"] == docs
    assert captured_call["output_dir"] == output
    assert captured_call["mode"] == "unattended"
    assert "Blueprint validation passed: True" in capsys.readouterr().out


def test_requirements_and_groundability_cli_load_existing_artifacts(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    store = ArtifactStore(tmp_path)
    requirements = AgentRequirements(
        original_brief="Build a source-grounded assistant.",
        agent_name="Notes assistant",
        purpose="Answer from notes.",
        audience="Readers",
        scope="Supplied notes.",
        tone="Neutral",
        required_capabilities=["Answer supported questions."],
    )
    store.save_json("requirements.json", requirements)
    store.save_json(
        "groundability_matrix.json",
        GroundabilityMatrix(requirement_id=requirements.id),
    )
    assert main(["requirements", "--artifact-dir", str(tmp_path)]) == 0
    assert "Notes assistant" in capsys.readouterr().out
    assert main(["groundability", "--artifact-dir", str(tmp_path)]) == 0
    assert requirements.id in capsys.readouterr().out


def test_agent_export_cli_copies_only_a_validated_definition(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    source = ArtifactStore(tmp_path / "source")
    blueprint = AgentBlueprint(
        name="Notes assistant",
        description="Answers source-grounded questions.",
        role="Answer only within the supported scope.",
        system_prompt="Cite valid evidence and refuse unsupported claims.",
        audience="Readers",
        scope="Supplied notes.",
        must_refuse_topics=["Unsupported facts."],
        grounding_policy="Use only verified evidence.",
        retrieval_configuration=RetrievalConfiguration(
            top_k=5,
            rrf_k=60,
            semantic_weight=1,
            bm25_weight=1,
            chunk_size=700,
            chunk_overlap=120,
        ),
        embedding_configuration=EmbeddingConfiguration(model_name="test", dimension=3),
        output_contract=OutputContract(
            format="markdown",
            required_fields=["answer", "citations"],
            instructions="Cite evidence.",
        ),
        citation_requirements=["Use valid evidence IDs."],
        generation_parameters=GenerationParameters(
            model="mock",
            temperature=0,
            prompt_version="v1",
            validation_attempts=1,
        ),
        safety_guardrails=["Do not fabricate facts."],
    )
    source.save_yaml("agent_definition.yaml", blueprint)
    source.save_json(
        "blueprint_validation.json",
        BlueprintValidation(passed=True, attempts=1),
    )
    output_directory = tmp_path / "export"
    assert main(
        [
            "agent-export",
            "--artifact-dir",
            str(source.root),
            "--output-dir",
            str(output_directory),
        ]
    ) == 0
    copied = ArtifactStore(output_directory).load_yaml(
        "agent_definition.yaml", AgentBlueprint
    )
    assert copied.agent_id == blueprint.agent_id
    assert str(output_directory / "agent_definition.yaml") in capsys.readouterr().out


def test_run_agent_cli_persists_structured_execution_result(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = AgentRunResult(
        agent_id="agent_test",
        agent_name="Notes assistant",
        query="What is known?",
        answer="The answer is unavailable.",
        formatted_output="The answer is unavailable.",
        support_status=CapabilitySupportStatus.UNSUPPORTED,
        refused=True,
        citation_validation=CitationValidation(
            valid=False,
            checked_citations=0,
            issues=["No source support."],
        ),
        output_contract_valid=True,
    )

    class FakeRuntime:
        artifact_directory = tmp_path

        @classmethod
        def load(cls, _path):
            return cls()

        def run(self, question):
            assert question == "What is known?"
            return result

    monkeypatch.setattr("app.cli.AgentRuntime", FakeRuntime)
    assert main(
        [
            "run-agent",
            "--agent-dir",
            str(tmp_path),
            "--question",
            "What is known?",
        ]
    ) == 0
    saved = ArtifactStore(tmp_path).load_json(
        f"runtime/{result.run_id}.json",
        AgentRunResult,
    )
    assert saved.answer == result.answer
    assert "refused: True" in capsys.readouterr().out
