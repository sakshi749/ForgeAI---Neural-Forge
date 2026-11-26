"""Runtime tests use the saved synthetic Phase 3 bundle and mocked model calls."""

import json
import shutil
from urllib.error import URLError
from pathlib import Path

import numpy as np
import pytest

from app.runner import AgentRuntime
from app.schemas.blueprint import CapabilitySupportStatus, ToolSelection
from app.schemas.runtime import RuntimeToolCall, ToolExecutionStatus
from app.tools.phase3 import CalculatorTool, OpenMeteoTool, build_phase3_registry
from app.runner.runtime import PermissionedToolExecutor

ROOT = Path(__file__).parent.parent
BUNDLE = ROOT / "artifacts" / "phase3-real-verified"
FACT = "Rotor inspection interval is 45 days."


class FixtureEmbeddings:
    model_name = "BAAI/bge-small-en-v1.5"
    dimension = 384

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self.dimension), dtype=np.float32)
        vectors[:, 0] = 1.0
        return vectors

    def embed_query(self, _text: str) -> np.ndarray:
        vector = np.zeros(self.dimension, dtype=np.float32)
        vector[0] = 1.0
        return vector


class MockRuntimeModel:
    model_name = "mock-runtime-model"

    def __init__(
        self,
        *,
        unsupported: bool = False,
        invalid_quote: bool = False,
        malformed_verification_once: bool = False,
        invalid_citation_id: bool = False,
        semantic_partial: bool = False,
    ) -> None:
        self.unsupported = unsupported
        self.invalid_quote = invalid_quote
        self.malformed_verification_once = malformed_verification_once
        self.invalid_citation_id = invalid_citation_id
        self.semantic_partial = semantic_partial
        self.verification_attempts = 0
        self.calls: list[str] = []

    def invoke(self, prompt: str, *, system: str | None = None) -> str:
        self.calls.append(system or "")
        payload = json.loads(prompt)
        if system and system.startswith("You are a conservative evidence verifier"):
            candidates = payload["evidence_candidates"]
            matching = next((item for item in candidates if FACT in item["text"]), None)
            if self.unsupported or matching is None:
                status, evidence = "UNSUPPORTED", []
            else:
                status = "PARTIALLY_SUPPORTED" if self.semantic_partial else "SUPPORTED"
                evidence = [{"evidence_id": matching["evidence_id"], "quote": FACT}]
            return json.dumps(
                {
                    "support_status": status,
                    "supporting_evidence": evidence,
                    "supporting_tool_names": [],
                    "coverage_explanation": "The requested interval is explicitly stated."
                    if evidence
                    else "No passage establishes this question.",
                    "identified_gap": "" if evidence else "The requested fact is not available.",
                    "required_agent_behavior": "Cite the passage." if evidence else "Refuse.",
                }
            )
        if system and system.startswith("You are an independent groundability adjudicator"):
            return json.dumps(
                {
                    "support_status": "PARTIALLY_SUPPORTED"
                    if self.semantic_partial
                    else "SUPPORTED",
                    "supporting_evidence": payload["explicit_fact_candidates"][:1],
                    "supporting_tool_names": [],
                    "coverage_explanation": "The source states the exact interval.",
                    "identified_gap": "",
                    "required_agent_behavior": "Cite the passage.",
                }
            )
        if system and system.startswith("You independently verify an agent answer"):
            self.verification_attempts += 1
            if self.malformed_verification_once and self.verification_attempts == 1:
                return json.dumps(
                    {
                        "support_status": "SUPPORTED",
                        "rationale": "Malformed omitted quote.",
                        "supporting_evidence": [
                            {"evidence_id": payload["citations"][0]["evidence_id"]}
                        ],
                        "supporting_tool_trace_ids": [],
                    }
                )
            draft_citations = payload["citations"]
            quote = "invalid quote" if self.invalid_quote else (
                draft_citations[0]["quote"] if draft_citations else ""
            )
            citations = (
                [{"evidence_id": draft_citations[0]["evidence_id"], "quote": quote}]
                if draft_citations
                else []
            )
            return json.dumps(
                {
                    "support_status": "SUPPORTED" if citations else "UNSUPPORTED",
                    "rationale": "The answer matches the cited source." if citations else "No support.",
                    "supporting_evidence": citations,
                    "supporting_tool_trace_ids": [],
                }
            )
        evidence = payload["retrieved_evidence"]
        record = next(item for item in evidence if FACT in item["text"])
        return json.dumps(
            {
                "answer": "The rotor inspection interval is 45 days.",
                "citations": [
                    {
                        "evidence_id": (
                            "ev_nonexistent" if self.invalid_citation_id else record["evidence_id"]
                        ),
                        "quote": FACT,
                    }
                ],
                "tool_citations": [],
                "tool_calls": [],
                "refused": False,
            }
        )


def _runtime(model: MockRuntimeModel) -> AgentRuntime:
    return AgentRuntime.load(
        BUNDLE,
        embeddings=FixtureEmbeddings(),
        model_client=model,
    )


def test_loads_saved_definition_and_returns_grounded_answer() -> None:
    model = MockRuntimeModel()
    runtime = _runtime(model)
    result = runtime.run("State the rotor inspection interval.")
    assert result.support_status == CapabilitySupportStatus.SUPPORTED
    assert not result.refused
    assert result.citations[0].quote == FACT
    assert result.citation_validation.valid
    assert result.output_contract_valid
    assert any("verified passages" in call for call in model.calls)


def test_exact_rotor_fact_resolves_partial_semantics_and_records_review() -> None:
    model = MockRuntimeModel(semantic_partial=True)
    result = _runtime(model).run("Is the rotor inspection interval 45 days?")
    assert result.support_status == CapabilitySupportStatus.SUPPORTED
    assert not result.refused
    assert result.citations[0].quote == FACT
    assert result.groundability_assessment is not None
    assert result.groundability_assessment.review_required
    assert [
        judgment.stage
        for judgment in result.groundability_assessment.verification_judgments
    ] == ["initial", "adjudication", "deterministic"]


def test_unsupported_question_is_refused_before_answer_generation() -> None:
    model = MockRuntimeModel(unsupported=True)
    result = _runtime(model).run("What is the depth of the ocean trench?")
    assert result.refused
    assert result.support_status == CapabilitySupportStatus.UNSUPPORTED
    assert not any("You are an evidence-grounded agent" in call for call in model.calls)


def test_malformed_citation_is_rejected_by_independent_verification() -> None:
    model = MockRuntimeModel(invalid_quote=True)
    result = _runtime(model).run("State the rotor inspection interval.")
    assert result.refused
    assert result.support_status == CapabilitySupportStatus.UNCERTAIN
    assert any("could not be independently verified" in issue for issue in result.validation_issues)


def test_unknown_evidence_id_fails_deterministic_citation_validation() -> None:
    result = _runtime(MockRuntimeModel(invalid_citation_id=True)).run(
        "State the rotor inspection interval."
    )
    assert result.refused
    assert not result.citation_validation.valid
    assert any("Unknown Evidence Passport ID" in issue for issue in result.validation_issues)


def test_malformed_verifier_response_is_retried_and_recorded() -> None:
    model = MockRuntimeModel(malformed_verification_once=True)
    result = _runtime(model).run("State the rotor inspection interval.")
    attempts = [call for call in result.model_calls if call.operation == "answer_verification"]
    assert result.support_status == CapabilitySupportStatus.SUPPORTED
    assert [call.success for call in attempts] == [False, True]
    assert attempts[0].error


def test_missing_retrieval_index_is_reported(tmp_path: Path) -> None:
    bundle = _copy_bundle(tmp_path)
    (bundle / "evidence" / "index" / "faiss.index").unlink()
    with pytest.raises(FileNotFoundError):
        AgentRuntime.load(bundle, embeddings=FixtureEmbeddings(), model_client=MockRuntimeModel())


def test_missing_original_source_document_is_reported(tmp_path: Path) -> None:
    bundle = _copy_bundle(tmp_path)
    data_path = bundle / "evidence" / "ingestion_data.json"
    data = json.loads(data_path.read_text(encoding="utf-8"))
    data["documents"][0]["source_path"] = str(tmp_path / "missing-source.txt")
    data_path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="Original source document is unavailable"):
        AgentRuntime.load(bundle, embeddings=FixtureEmbeddings(), model_client=MockRuntimeModel())


def test_invalid_output_contract_is_reported_in_run_result() -> None:
    runtime = _runtime(MockRuntimeModel())
    runtime.blueprint.output_contract = runtime.blueprint.output_contract.model_copy(
        update={"required_fields": ["answer", "citations", "unsupported_field"]}
    )
    result = runtime.run("State the rotor inspection interval.")
    assert not result.output_contract_valid
    assert any("Output contract fields are not supplied" in issue for issue in result.validation_issues)


def test_permissioned_tool_executor_validates_and_denies_calls(tmp_path: Path) -> None:
    csv_path = tmp_path / "limits.csv"
    csv_path.write_text("component,limit\npump,18 bar\n", encoding="utf-8")
    registry = build_phase3_registry({"limits.csv": csv_path})
    selection = ToolSelection(
        name="calculator",
        description="Perform required arithmetic.",
        rationale="The brief requires computed totals.",
        execution_status="executable",
    )
    executor = PermissionedToolExecutor(registry, [selection])
    successful = executor.execute(
        RuntimeToolCall(tool_name="calculator", arguments={"expression": "6 * 7"})
    )
    assert successful.status == ToolExecutionStatus.SUCCEEDED
    assert successful.output == {"result": "42"}
    denied = executor.execute(
        RuntimeToolCall(
            tool_name="csv_lookup",
            arguments={"filename": "limits.csv", "column": "component", "value": "pump"},
        )
    )
    assert denied.status == ToolExecutionStatus.DENIED
    with pytest.raises(ValueError):
        CalculatorTool().run({"expression": "__import__('os').system('whoami')"})


def test_weather_api_failure_is_explicit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FailedOpener:
        def open(self, *_args, **_kwargs):
            raise URLError("network unavailable")

    monkeypatch.setattr(
        "app.tools.phase3.request.build_opener",
        lambda *_args, **_kwargs: FailedOpener(),
    )
    with pytest.raises(RuntimeError, match="Open-Meteo request failed"):
        OpenMeteoTool(timeout=0.1).run({"latitude": 1, "longitude": 2})


def _copy_bundle(tmp_path: Path) -> Path:
    bundle = tmp_path / "bundle"
    shutil.copytree(BUNDLE, bundle)
    return bundle
