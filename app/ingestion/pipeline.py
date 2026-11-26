"""Folder ingestion orchestration and Evidence Passport artifact export."""

import json
from pathlib import Path

from app.config import Settings, get_settings
from app.ingestion.chunking import chunk_documents
from app.ingestion.loader import extract_folder
from app.ingestion.models import IngestionReport, IngestionResult, IngestionWarning


def ingest_directory(
    source_directory: Path,
    *,
    settings: Settings | None = None,
) -> IngestionResult:
    """Extract a folder and produce deterministic, source-linked evidence chunks."""

    active_settings = settings or get_settings()
    documents, warnings = extract_folder(source_directory)
    evidence = chunk_documents(
        documents,
        chunk_size=active_settings.chunk_size,
        overlap=active_settings.chunk_overlap,
    )
    return IngestionResult(
        source_directory=str(Path(source_directory).resolve()),
        documents=documents,
        evidence=evidence,
        warnings=warnings,
        chunk_size=active_settings.chunk_size,
        chunk_overlap=active_settings.chunk_overlap,
    )


def _report(result: IngestionResult, warnings: list[IngestionWarning]) -> IngestionReport:
    return IngestionReport(
        source_directory=result.source_directory,
        documents_seen=len(result.documents),
        documents_extracted=sum(doc.extraction_status == "extracted" for doc in result.documents),
        documents_empty=sum(doc.extraction_status == "empty" for doc in result.documents),
        documents_failed=sum(doc.extraction_status == "error" for doc in result.documents),
        unsupported_files=sum(doc.extraction_status == "unsupported" for doc in result.documents),
        evidence_chunks=len(result.evidence),
        warnings=warnings,
    )


def write_ingestion_artifacts(
    result: IngestionResult,
    output_directory: Path,
    *,
    embedding_model: str = "BAAI/bge-small-en-v1.5",
    top_k: int = 5,
    rrf_k: int = 60,
    semantic_weight: float = 1.0,
    bm25_weight: float = 1.0,
) -> list[Path]:
    """Write reusable source manifests, passport, report, and retrieval settings."""

    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    warnings = list(result.warnings)
    source_documents: list[dict[str, object]] = []
    for document in result.documents:
        available = Path(document.source_path).is_file()
        if not available:
            warnings.append(
                IngestionWarning(
                    code="source_unavailable",
                    message=f"Original source file is unavailable: {document.source_path}",
                    source_filename=document.filename,
                    severity="warning",
                )
            )
        source_documents.append(
            {
                **document.model_dump(mode="json"),
                "source_reference_available": available,
            }
        )
    manifest = {
        "source_directory": result.source_directory,
        "documents": source_documents,
    }
    passport = {
        "source_directory": result.source_directory,
        "evidence_count": len(result.evidence),
        "source_documents": [
            {
                "document_id": document.document_id,
                "document_hash": document.document_hash,
                "filename": document.filename,
                "source_path": document.source_path,
                "source_reference_available": Path(document.source_path).is_file(),
            }
            for document in result.documents
        ],
        "evidence": [item.model_dump(mode="json") for item in result.evidence],
        "warnings": [warning.model_dump(mode="json") for warning in warnings],
    }
    report = _report(result, warnings)
    retrieval_config = {
        "embedding_model": embedding_model,
        "embedding_dimension": None,
        "chunk_size": result.chunk_size,
        "chunk_overlap": result.chunk_overlap,
        "top_k": top_k,
        "rrf_k": rrf_k,
        "semantic_weight": semantic_weight,
        "bm25_weight": bm25_weight,
        "semantic_index": "faiss.index",
        "lexical_index": "evidence.json (BM25 rebuilt on load)",
    }
    payloads = {
        "document_manifest.json": manifest,
        "evidence_passport.json": passport,
        "ingestion_report.json": report.model_dump(mode="json"),
        "retrieval_config.json": retrieval_config,
        "ingestion_data.json": result.model_dump(mode="json"),
    }
    written: list[Path] = []
    for filename, payload in payloads.items():
        target = output_directory / filename
        target.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        written.append(target)
    return written


def load_ingestion_artifacts(directory: Path) -> IngestionResult:
    """Reload the source text and evidence records from an ingestion bundle."""

    source = Path(directory) / "ingestion_data.json"
    if not source.is_file():
        raise FileNotFoundError(f"Ingestion bundle not found: {source}")
    return IngestionResult.model_validate(json.loads(source.read_text(encoding="utf-8")))


def export_ingestion_artifacts(
    ingestion_directory: Path,
    output_directory: Path | None = None,
    *,
    settings: Settings | None = None,
) -> list[Path]:
    """Re-export passport artifacts from a previously saved ingestion bundle."""

    active_settings = settings or get_settings()
    result = load_ingestion_artifacts(ingestion_directory)
    destination = Path(output_directory or ingestion_directory)
    persisted_config_path = Path(ingestion_directory) / "retrieval_config.json"
    persisted_config = None
    if destination.resolve() == Path(ingestion_directory).resolve() and persisted_config_path.is_file():
        existing_config = json.loads(persisted_config_path.read_text(encoding="utf-8"))
        if existing_config.get("embedding_dimension") is not None:
            persisted_config = existing_config
    written = write_ingestion_artifacts(
        result,
        destination,
        embedding_model=active_settings.embedding_model,
        top_k=active_settings.retrieval_top_k,
        rrf_k=active_settings.retrieval_rrf_k,
        semantic_weight=active_settings.semantic_weight,
        bm25_weight=active_settings.bm25_weight,
    )
    if persisted_config is not None:
        persisted_config_path.write_text(
            json.dumps(persisted_config, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return written
