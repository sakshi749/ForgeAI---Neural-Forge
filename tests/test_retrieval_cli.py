"""CLI integration tests using the synthetic evidence fixture."""

import json
from pathlib import Path

import numpy as np

from app.cli import main

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "documents"


class FakeEmbeddings:
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self.dimension = 3

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self._vector(text) for text in texts]).astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self._vector(text)

    @staticmethod
    def _vector(text: str) -> np.ndarray:
        vector = np.asarray([float("turbine" in text.casefold()), 1.0, 0.0], dtype=np.float32)
        return vector / np.linalg.norm(vector)


def test_phase_two_cli_ingest_index_search_and_export(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    output = tmp_path / "bundle"
    monkeypatch.setattr("app.cli.SentenceTransformerEmbeddings", FakeEmbeddings)
    monkeypatch.setattr("app.retrieval.hybrid.SentenceTransformerEmbeddings", FakeEmbeddings)
    assert main(["inspect", "--input-dir", str(FIXTURE_DIR)]) == 0
    assert "Documents found: 3" in capsys.readouterr().out
    assert main(
        ["ingest", "--input-dir", str(FIXTURE_DIR), "--output-dir", str(output)]
    ) == 0
    assert (output / "evidence_passport.json").is_file()
    capsys.readouterr()
    assert main(
        [
            "index",
            "--ingestion-dir",
            str(output),
            "--index-dir",
            str(output),
        ]
    ) == 0
    assert (output / "faiss.index").is_file()
    capsys.readouterr()
    assert main(
        ["search", "--index-dir", str(output), "--query", "turbine"]
    ) == 0
    response = json.loads(capsys.readouterr().out)
    assert response
    assert "source_reference" in response[0]
    assert main(
        [
            "export",
            "--ingestion-dir",
            str(output),
        ]
    ) == 0
    assert (output / "evidence_passport.json").is_file()
    assert main(
        ["search", "--index-dir", str(output), "--query", "turbine"]
    ) == 0
