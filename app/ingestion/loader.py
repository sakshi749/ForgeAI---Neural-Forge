"""Extract source text and stable document metadata from common file formats."""

import hashlib
import io
import re
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd
import pymupdf as fitz
from docx import Document
from docx.document import Document as DocumentType
from docx.opc.exceptions import PackageNotFoundError
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph
from lxml.etree import XMLSyntaxError

from app.ingestion.models import (
    ExtractedDocument,
    IngestionWarning,
    SourcePassage,
)

_SUPPORTED = {".pdf", ".csv", ".docx", ".txt", ".md", ".markdown"}
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*#*\s*$")


def _warning(code: str, message: str, filename: str, severity: str = "warning") -> IngestionWarning:
    return IngestionWarning(
        code=code,
        message=message,
        source_filename=filename,
        severity=severity,
    )


def _decode(raw: bytes) -> tuple[str, str | None]:
    try:
        return raw.decode("utf-8-sig"), None
    except UnicodeDecodeError:
        return raw.decode("cp1252"), "Text was decoded with Windows-1252 after UTF-8 decoding failed."


def _markdown_sections(text: str) -> list[tuple[str | None, str]]:
    lines = text.splitlines(keepends=True)
    if not lines:
        return [(None, text)]
    sections: list[tuple[str | None, str]] = []
    title: str | None = None
    pieces: list[str] = []
    for line in lines:
        match = _HEADING.match(line.rstrip("\r\n"))
        if match and pieces:
            sections.append((title, "".join(pieces)))
            pieces = []
        if match:
            title = match.group(1).strip()
        pieces.append(line)
    if pieces:
        sections.append((title, "".join(pieces)))
    return sections


def _iter_docx_blocks(parent: DocumentType) -> Any:
    for child in parent.element.body.iterchildren():
        if isinstance(child, CT_P):
            yield Paragraph(child, parent)
        elif isinstance(child, CT_Tbl):
            yield Table(child, parent)


def _extract_docx(raw: bytes) -> list[tuple[str, dict[str, Any]]]:
    doc = Document(io.BytesIO(raw))
    sections: list[tuple[str, list[str]]] = []
    heading: str | None = None
    current: list[str] = []
    for block in _iter_docx_blocks(doc):
        if isinstance(block, Paragraph):
            text = block.text
            if block.style is not None and block.style.name.startswith("Heading") and text.strip():
                if current:
                    sections.append((heading, current))
                    current = []
                heading = text.strip()
            if text:
                current.append(text)
        elif isinstance(block, Table):
            for row in block.rows:
                values = [cell.text for cell in row.cells]
                current.append(" | ".join(values))
    if current:
        sections.append((heading, current))
    entries: list[tuple[str, dict[str, Any]]] = []
    for title, lines in sections:
        if any(line.strip() for line in lines):
            entries.append(
                (
                    "\n".join(lines),
                    {
                        "section": title,
                        "_separator_before": "\n" if entries else "",
                    },
                )
            )
    return entries


def _make_document(
    path: Path,
    relative_path: str,
    raw: bytes,
    chunk_records: list[tuple[str, dict[str, Any]]] | None = None,
    warnings: list[IngestionWarning] | None = None,
    status: str | None = None,
) -> ExtractedDocument:
    digest = hashlib.sha256(raw).hexdigest()
    document_seed = f"{relative_path.casefold()}\0{digest}".encode("utf-8")
    document_id = "doc_" + hashlib.sha256(document_seed).hexdigest()[:24]
    warning_list = list(warnings or [])
    entries = chunk_records or []
    extracted_parts: list[str] = []
    passages: list[SourcePassage] = []
    offset = 0
    for text, metadata in entries:
        separator = str(metadata.get("_separator_before", ""))
        extracted_parts.append(separator)
        offset += len(separator)
        start = offset
        end = start + len(text)
        passage_metadata = {
            key: value for key, value in metadata.items() if not key.startswith("_")
        }
        passages.append(
            SourcePassage(
                text=text,
                start_offset=start,
                end_offset=end,
                **passage_metadata,
            )
        )
        extracted_parts.append(text)
        offset = end
    extracted_text = "".join(extracted_parts)
    if status is None:
        status = "extracted" if extracted_text.strip() else "empty"
        if status == "empty":
            warning_list.append(
                _warning("empty_document", "No extractable text was found.", relative_path)
            )
    return ExtractedDocument(
        document_id=document_id,
        filename=relative_path,
        source_path=str(path.resolve()),
        document_hash=digest,
        file_type=path.suffix.lower().lstrip("."),
        source_size_bytes=len(raw),
        extraction_status=status,
        extracted_text=extracted_text,
        passages=passages,
        warnings=warning_list,
    )


def extract_file(path: Path, relative_path: str | None = None) -> ExtractedDocument:
    """Extract one supported document, recording failures instead of fabricating text."""

    path = Path(path)
    filename = relative_path or path.name
    try:
        raw = path.read_bytes()
    except OSError as exc:
        digest = ""
        document_id = "doc_" + hashlib.sha256(
            f"{filename.casefold()}\0unavailable".encode("utf-8")
        ).hexdigest()[:24]
        return ExtractedDocument(
            document_id=document_id,
            filename=filename,
            source_path=str(path.resolve()),
            document_hash=digest,
            file_type=path.suffix.lower().lstrip("."),
            source_size_bytes=None,
            extraction_status="error",
            warnings=[
                _warning(
                    "read_error",
                    f"Source bytes and SHA-256 are unavailable: {exc}",
                    filename,
                    "error",
                )
            ],
        )

    if path.suffix.lower() not in _SUPPORTED:
        record = _make_document(path, filename, raw, status="unsupported")
        record.warnings.append(
            _warning("unsupported_format", f"Unsupported file format: {path.suffix or '(none)'}", filename)
        )
        return record

    warnings: list[IngestionWarning] = []
    try:
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            entries: list[tuple[str, dict[str, Any]]] = []
            with fitz.open(stream=raw, filetype="pdf") as pdf:
                for page_number, page in enumerate(pdf, start=1):
                    page_text = page.get_text("text")
                    if page_text.strip():
                        entries.append((page_text, {"page_number": page_number}))
                    else:
                        warnings.append(
                            _warning(
                                "empty_pdf_page",
                                f"Page {page_number} has no extractable text; it may be scanned.",
                                filename,
                            )
                        )
        elif suffix == ".csv":
            if not raw.strip():
                return _make_document(
                    path,
                    filename,
                    raw,
                    warnings=[_warning("empty_document", "CSV file contains no data.", filename)],
                    status="empty",
                )
            try:
                frame = pd.read_csv(
                    io.BytesIO(raw),
                    dtype=str,
                    keep_default_na=False,
                    encoding="utf-8-sig",
                    skip_blank_lines=False,
                )
            except UnicodeDecodeError:
                frame = pd.read_csv(
                    io.BytesIO(raw),
                    dtype=str,
                    keep_default_na=False,
                    encoding="cp1252",
                    skip_blank_lines=False,
                )
                warnings.append(
                    _warning("encoding_fallback", "CSV was decoded using Windows-1252.", filename)
                )
            headers = [str(column) for column in frame.columns]
            entries = []
            for row_index, row in frame.iterrows():
                cells = [str(row[column]) for column in frame.columns]
                if not any(value.strip() for value in cells):
                    continue
                row_text = "\n".join(f"{header}: {value}" for header, value in zip(headers, cells))
                entries.append(
                    (
                        row_text,
                        {
                            "csv_row": int(row_index) + 2,
                            "csv_columns": headers,
                            "_separator_before": "\n" if entries else "",
                        },
                    )
                )
        elif suffix == ".docx":
            entries = _extract_docx(raw)
        else:
            text, decode_warning = _decode(raw)
            if decode_warning:
                warnings.append(_warning("encoding_fallback", decode_warning, filename))
            if suffix in {".md", ".markdown"}:
                entries = [
                    (body, {"section": section})
                    for section, body in _markdown_sections(text)
                ]
            else:
                entries = [(text, {})]
        return _make_document(path, filename, raw, entries, warnings)
    except (
        fitz.FileDataError,
        RuntimeError,
        ValueError,
        OSError,
        UnicodeError,
        zipfile.BadZipFile,
        PackageNotFoundError,
        XMLSyntaxError,
    ) as exc:
        return _make_document(
            path,
            filename,
            raw,
            warnings=[_warning("extraction_error", f"{type(exc).__name__}: {exc}", filename, "error")],
            status="error",
        )


def extract_folder(folder: Path) -> tuple[list[ExtractedDocument], list[IngestionWarning]]:
    """Extract every regular file under a folder in deterministic relative-path order."""

    folder = Path(folder)
    if not folder.exists():
        raise FileNotFoundError(f"Document folder does not exist: {folder}")
    if not folder.is_dir():
        raise NotADirectoryError(f"Document source is not a folder: {folder}")
    documents: list[ExtractedDocument] = []
    warnings: list[IngestionWarning] = []
    for path in sorted((candidate for candidate in folder.rglob("*") if candidate.is_file()), key=lambda item: item.as_posix().casefold()):
        relative = path.relative_to(folder).as_posix()
        document = extract_file(path, relative)
        documents.append(document)
        warnings.extend(document.warnings)
    if not documents:
        warnings.append(
            _warning("empty_folder", "The source folder contains no files.", str(folder))
        )
    return documents, warnings
