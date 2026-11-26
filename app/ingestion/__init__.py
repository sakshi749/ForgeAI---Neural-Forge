"""Document extraction, chunking, and source-provenance records."""

from app.ingestion.chunking import chunk_documents, resolve_evidence
from app.ingestion.loader import extract_file, extract_folder
from app.ingestion.models import (
    ExtractedDocument,
    EvidenceRecord,
    IngestionReport,
    IngestionResult,
    IngestionWarning,
    SourcePassage,
)
from app.ingestion.pipeline import (
    export_ingestion_artifacts,
    ingest_directory,
    load_ingestion_artifacts,
    write_ingestion_artifacts,
)

__all__ = [
    "ExtractedDocument",
    "EvidenceRecord",
    "IngestionReport",
    "IngestionResult",
    "IngestionWarning",
    "SourcePassage",
    "chunk_documents",
    "extract_file",
    "extract_folder",
    "export_ingestion_artifacts",
    "ingest_directory",
    "load_ingestion_artifacts",
    "resolve_evidence",
    "write_ingestion_artifacts",
]
