"""Tests for source extraction, evidence identity, and hybrid retrieval."""

import json
from pathlib import Path

import fitz
import numpy as np
import pytest
from docx import Document

from app.config import Settings
from app.ingestion import (
    chunk_documents,
    extract_file,
    extract_folder,
    ingest_directory,
    resolve_evidence,
    write_ingestion_artifacts,
)
from app.retrieval import HybridRetriever, SentenceTransformerEmbeddings

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "documents"


class FakeEmbeddings:
    model_name = "test-embeddings"
    dimension = 4

    @staticmethod
    def _vector(text: str) -> np.ndarray:
        lowered = text.casefold()
        vector = np.zeros(4, dtype=np.float32)
        if "turbine" in lowered:
            vector[0] = 1
        elif "pump" in lowered:
            vector[1] = 1
        elif "valve" in lowered:
            vector[2] = 1
        else:
            vector[3] = 1
        return vector / np.linalg.norm(vector)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self._vector(text) for text in texts]).astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self._vector(text)


def _docx_file(path: Path) -> None:
    doc = Document()
    doc.add_heading("Calibration", level=1)
    doc.add_paragraph("Calibration interval is 45 days.")
    doc.save(path)


def _pdf_file(path: Path) -> None:
    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text((50, 50), "The rotor speed limit is 1,500 RPM.")
    pdf.save(path)
    pdf.close()


def _records() -> list:
    docs, _warnings = extract_folder(FIXTURE_DIR)
    return chunk_documents(docs)


def test_pdf_extraction_records_text_and_page_number(tmp_path: Path) -> None:
    source = tmp_path / "source.pdf"
    _pdf_file(source)
    document = extract_file(source)
    assert document.extraction_status == "extracted"
    assert "1,500 RPM" in document.extracted_text
    assert document.passages[0].page_number == 1


def test_csv_records_row_and_column_provenance_without_splitting_rows() -> None:
    csv_path = FIXTURE_DIR / "component_limits.csv"
    document = extract_file(csv_path)
    evidence = chunk_documents([document], chunk_size=8, overlap=2)
    assert [item.csv_row for item in evidence] == [2, 3]
    assert evidence[0].csv_columns == ["component", "limit"]
    assert "pump" in evidence[0].text
    assert "18 bar" in evidence[0].text
    assert len(evidence[0].text) > 8


def test_csv_row_reference_accounts_for_blank_records(tmp_path: Path) -> None:
    source = tmp_path / "with_blank_row.csv"
    source.write_text("name,value\n\npump,18 bar\n", encoding="utf-8")
    document = extract_file(source)
    evidence = chunk_documents([document])
    assert len(evidence) == 1
    assert evidence[0].csv_row == 3


def test_docx_extracts_paragraphs_and_heading_section(tmp_path: Path) -> None:
    source = tmp_path / "maintenance.docx"
    _docx_file(source)
    document = extract_file(source)
    evidence = chunk_documents([document])
    assert document.extraction_status == "extracted"
    assert "Calibration interval is 45 days." in document.extracted_text
    assert evidence[0].section == "Calibration"


def test_markdown_extraction_preserves_exact_source_bytes() -> None:
    source = FIXTURE_DIR / "service_notes.md"
    document = extract_file(source)
    assert document.extracted_text == source.read_bytes().decode("utf-8-sig")
    assert all(
        document.extracted_text[item.start_offset:item.end_offset] == item.text
        for item in document.passages
    )


def test_empty_document_and_empty_folder_are_reported(tmp_path: Path) -> None:
    empty_file = tmp_path / "empty.txt"
    empty_file.write_text("", encoding="utf-8")
    document = extract_file(empty_file)
    assert document.extraction_status == "empty"
    assert document.warnings[0].code == "empty_document"
    empty_folder = tmp_path / "empty_folder"
    empty_folder.mkdir()
    documents, warnings = extract_folder(empty_folder)
    assert documents == []
    assert warnings[0].code == "empty_folder"


def test_corrupt_pdf_and_docx_are_reported_without_fake_passages(tmp_path: Path) -> None:
    broken_pdf = tmp_path / "broken.pdf"
    broken_pdf.write_bytes(b"not a PDF")
    broken_docx = tmp_path / "broken.docx"
    broken_docx.write_bytes(b"not a DOCX")
    pdf_document = extract_file(broken_pdf)
    docx_document = extract_file(broken_docx)
    assert pdf_document.extraction_status == "error"
    assert docx_document.extraction_status == "error"
    assert not pdf_document.passages
    assert not docx_document.passages
    assert pdf_document.warnings[0].code == "extraction_error"


def test_scanned_pdf_and_unsupported_file_are_reported(tmp_path: Path) -> None:
    scanned_pdf = tmp_path / "scanned.pdf"
    pdf = fitz.open()
    pdf.new_page()
    pdf.save(scanned_pdf)
    pdf.close()
    image_only = extract_file(scanned_pdf)
    assert image_only.extraction_status == "empty"
    assert any(item.code == "empty_pdf_page" for item in image_only.warnings)

    unsupported = tmp_path / "notes.bin"
    unsupported.write_bytes(b"opaque")
    unknown = extract_file(unsupported)
    assert unknown.extraction_status == "unsupported"
    assert unknown.document_hash


def test_evidence_ids_are_deterministic_for_same_source(tmp_path: Path) -> None:
    source = tmp_path / "stable.txt"
    source.write_text("A known fact: the turbine speed is 1,200 RPM.", encoding="utf-8")
    first = chunk_documents([extract_file(source)])
    second = chunk_documents([extract_file(source)])
    assert first[0].document_id == second[0].document_id
    assert first[0].evidence_id == second[0].evidence_id


def test_chunk_metadata_offsets_and_evidence_resolution() -> None:
    documents, _warnings = extract_folder(FIXTURE_DIR)
    evidence = chunk_documents(documents, chunk_size=36, overlap=8)
    machine_document = next(item for item in documents if item.filename == "machine_notes.txt")
    chunks = [item for item in evidence if item.document_id == machine_document.document_id]
    assert len(chunks) > 1
    for item in chunks:
        assert item.document_hash == machine_document.document_hash
        assert item.source_filename == machine_document.filename
        assert resolve_evidence(item.evidence_id, documents, evidence) == item.text


def test_faiss_semantic_retrieval_returns_source_evidence() -> None:
    retriever = HybridRetriever(FakeEmbeddings(), top_k=2)
    retriever.build(_records())
    results = retriever.search("turbine")
    assert results
    assert results[0].semantic_rank == 1
    assert "turbine" in results[0].passage_text.casefold()
    assert results[0].source_reference["filename"] == "machine_notes.txt"


def test_embedding_dimension_mismatch_is_rejected() -> None:
    class WrongDimensions(FakeEmbeddings):
        dimension = 3

        def embed_documents(self, texts: list[str]) -> np.ndarray:
            return np.ones((len(texts), 2), dtype=np.float32)

    retriever = HybridRetriever(WrongDimensions())
    with pytest.raises(ValueError, match="Embedding batch shape"):
        retriever.build(_records())


def test_bm25_retrieval_ranks_exact_lexical_match_first() -> None:
    retriever = HybridRetriever(FakeEmbeddings(), top_k=2)
    retriever.build(_records())
    result = retriever.search("22")
    assert result
    assert result[0].bm25_rank == 1
    assert "22 bar" in result[0].passage_text


def test_hybrid_fusion_combines_independent_ranked_results() -> None:
    retriever = HybridRetriever(FakeEmbeddings(), top_k=2, rrf_k=10)
    retriever.build(_records())
    result = retriever.search("valve 22")[0]
    assert result.semantic_rank == 1
    assert result.bm25_rank == 1
    assert result.fusion_score == pytest.approx(2 / 11)


def test_index_persistence_preserves_search_results(tmp_path: Path) -> None:
    retriever = HybridRetriever(FakeEmbeddings(), top_k=2)
    retriever.build(_records())
    expected = [item.evidence_id for item in retriever.search("turbine")]
    retriever.save(tmp_path)
    loaded = HybridRetriever.load(tmp_path, FakeEmbeddings())
    assert [item.evidence_id for item in loaded.search("turbine")] == expected


def test_embedding_batch_cache_reuses_duplicate_text(monkeypatch: pytest.MonkeyPatch) -> None:
    class Model:
        calls = 0

        def get_sentence_embedding_dimension(self) -> int:
            return 4

        def encode(self, texts, **_kwargs):
            self.calls += 1
            return np.asarray([[1, 2, 3, 4] for _ in texts], dtype=np.float32)

    provider = SentenceTransformerEmbeddings("fake-model")
    model = Model()
    monkeypatch.setattr(provider, "_load_model", lambda: model)
    vectors = provider.embed_documents(["same fact", "same fact"])
    assert model.calls == 1
    assert vectors[0] == pytest.approx(vectors[1])
    assert np.linalg.norm(vectors[0]) == pytest.approx(1.0)


def test_passport_export_includes_all_required_manifests(tmp_path: Path) -> None:
    result = ingest_directory(FIXTURE_DIR, settings=Settings(_env_file=None))
    paths = write_ingestion_artifacts(result, tmp_path)
    assert {path.name for path in paths} >= {
        "document_manifest.json",
        "evidence_passport.json",
        "ingestion_report.json",
        "retrieval_config.json",
    }
    passport = json.loads((tmp_path / "evidence_passport.json").read_text(encoding="utf-8"))
    assert passport["evidence_count"] == len(result.evidence)
    assert passport["evidence"][0]["source_filename"]
