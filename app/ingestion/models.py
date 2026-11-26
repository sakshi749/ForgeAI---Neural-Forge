"""Records created while extracting documents and creating evidence chunks."""

from pydantic import BaseModel, ConfigDict, Field


class IngestionWarning(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str
    message: str
    source_filename: str | None = None
    severity: str = "warning"


class SourcePassage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    start_offset: int
    end_offset: int
    page_number: int | None = None
    section: str | None = None
    csv_row: int | None = None
    csv_columns: list[str] = Field(default_factory=list)


class ExtractedDocument(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: str
    filename: str
    source_path: str
    document_hash: str
    file_type: str
    source_size_bytes: int | None = None
    extraction_status: str
    extracted_text: str = ""
    passages: list[SourcePassage] = Field(default_factory=list)
    warnings: list[IngestionWarning] = Field(default_factory=list)


class EvidenceRecord(BaseModel):
    """A chunk with stable provenance and end-exclusive offsets into document text."""

    model_config = ConfigDict(extra="forbid")

    evidence_id: str
    document_id: str
    document_hash: str
    source_filename: str
    page_number: int | None = None
    section: str | None = None
    csv_row: int | None = None
    csv_columns: list[str] = Field(default_factory=list)
    chunk_id: str
    text: str
    character_offsets: tuple[int, int]
    extraction_status: str

    @property
    def source_reference(self) -> dict[str, str | int | list[str] | None]:
        return {
            "filename": self.source_filename,
            "page_number": self.page_number,
            "section": self.section,
            "csv_row": self.csv_row,
            "csv_columns": self.csv_columns,
        }


class IngestionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_directory: str
    documents: list[ExtractedDocument] = Field(default_factory=list)
    evidence: list[EvidenceRecord] = Field(default_factory=list)
    warnings: list[IngestionWarning] = Field(default_factory=list)
    chunk_size: int
    chunk_overlap: int


class IngestionReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_directory: str
    documents_seen: int
    documents_extracted: int
    documents_empty: int
    documents_failed: int
    unsupported_files: int
    evidence_chunks: int
    warnings: list[IngestionWarning] = Field(default_factory=list)
