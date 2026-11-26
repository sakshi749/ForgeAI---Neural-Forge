"""Deterministic, provenance-preserving chunk construction."""

import hashlib

from app.ingestion.models import ExtractedDocument, EvidenceRecord


def _chunk_ranges(text: str, chunk_size: int, overlap: int) -> list[tuple[int, int]]:
    if chunk_size < 1:
        raise ValueError("chunk_size must be greater than zero.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size.")
    if not text:
        return []
    ranges: list[tuple[int, int]] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            newline = text.rfind("\n", start + max(1, chunk_size // 2), end)
            if newline > start:
                end = newline + 1
        ranges.append((start, end))
        if end == len(text):
            break
        start = max(start + 1, end - overlap)
    return ranges


def chunk_documents(
    documents: list[ExtractedDocument],
    *,
    chunk_size: int = 700,
    overlap: int = 120,
) -> list[EvidenceRecord]:
    """Create stable evidence records while keeping each CSV row indivisible."""

    evidence: list[EvidenceRecord] = []
    for document in documents:
        if document.extraction_status != "extracted":
            continue
        for passage in document.passages:
            ranges = (
                [(0, len(passage.text))]
                if passage.csv_row is not None
                else _chunk_ranges(passage.text, chunk_size, overlap)
            )
            for start, end in ranges:
                text = passage.text[start:end]
                if not text.strip():
                    continue
                offsets = (passage.start_offset + start, passage.start_offset + end)
                stable_seed = (
                    f"{document.document_id}\0{offsets[0]}\0{offsets[1]}\0{text}"
                ).encode("utf-8")
                stable_id = hashlib.sha256(stable_seed).hexdigest()[:24]
                evidence.append(
                    EvidenceRecord(
                        evidence_id=f"ev_{stable_id}",
                        document_id=document.document_id,
                        document_hash=document.document_hash,
                        source_filename=document.filename,
                        page_number=passage.page_number,
                        section=passage.section,
                        csv_row=passage.csv_row,
                        csv_columns=passage.csv_columns,
                        chunk_id=f"chunk_{stable_id}",
                        text=text,
                        character_offsets=offsets,
                        extraction_status=document.extraction_status,
                    )
                )
    return evidence


def resolve_evidence(evidence_id: str, documents: list[ExtractedDocument], evidence: list[EvidenceRecord]) -> str:
    """Resolve an evidence id to its exact extracted passage text."""

    matches = [item for item in evidence if item.evidence_id == evidence_id]
    if not matches:
        raise KeyError(f"Evidence ID not found: {evidence_id}")
    record = matches[0]
    document = next((item for item in documents if item.document_id == record.document_id), None)
    if document is None:
        raise KeyError(f"Source document is unavailable for evidence ID: {evidence_id}")
    start, end = record.character_offsets
    resolved = document.extracted_text[start:end]
    if resolved != record.text:
        raise ValueError(f"Stored source offsets do not match evidence ID: {evidence_id}")
    return resolved
