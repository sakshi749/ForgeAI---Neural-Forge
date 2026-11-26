"""Tests for JSON and YAML artifact storage."""

from pathlib import Path

import pytest

from app.schemas import AgentRequirement, EvaluationResult
from app.storage import ArtifactStore


def test_json_round_trip(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path)
    original = AgentRequirement(
        title="Notes agent",
        raw_request="Answer only from the notes I provide.",
        goals=["Stay inside the notes"],
    )
    store.save_json("requirements/notes.json", original)
    loaded = store.load_json("requirements/notes.json", AgentRequirement)
    assert loaded.id == original.id
    assert loaded.goals == ["Stay inside the notes"]
    assert store.list_artifacts() == ["requirements/notes.json"]


def test_yaml_round_trip_preserves_yes_as_text(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path)
    original = AgentRequirement(
        title="Notes agent",
        raw_request="yes",
        constraints=["no"],
    )
    store.save_yaml("requirements/notes.yaml", original)
    loaded = store.load_yaml("requirements/notes.yaml", AgentRequirement)
    assert loaded.raw_request == "yes"
    assert loaded.constraints == ["no"]


def test_yml_suffix_is_accepted(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path)
    original = AgentRequirement(title="Notes agent", raw_request="Answer from notes.")
    store.save_yaml("requirements/notes.yml", original)
    loaded = store.load_yaml("requirements/notes.yml", AgentRequirement)
    assert loaded.title == "Notes agent"


def test_wrong_suffix_is_rejected(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path)
    original = AgentRequirement(title="Notes agent", raw_request="Answer from notes.")
    with pytest.raises(ValueError, match="must end with"):
        store.save_json("requirements/notes.yaml", original)


def test_path_escape_is_rejected(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path)
    original = AgentRequirement(title="Notes agent", raw_request="Answer from notes.")
    with pytest.raises(ValueError, match="must stay inside"):
        store.save_json("../outside.json", original)


def test_missing_file_raises(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path)
    with pytest.raises(FileNotFoundError):
        store.load_json("missing.json", AgentRequirement)


def test_result_score_stays_null_on_disk(tmp_path: Path) -> None:
    store = ArtifactStore(tmp_path)
    result = EvaluationResult(
        case_id="case_example",
        agent_id="agent_example",
        agent_version=1,
        model="qwen2.5:3b",
        output_text="The notes do not say.",
    )
    path = store.save_json("results/one.json", result)
    text = path.read_text(encoding="utf-8")
    assert '"score": null' in text
    assert '"passed": null' in text
    loaded = store.load_json("results/one.json", EvaluationResult)
    assert loaded.score is None
    assert loaded.passed is None
