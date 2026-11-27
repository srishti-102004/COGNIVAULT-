"""Validated data structures shared across Cognivault."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class Section(BaseModel):
    """A unit of extracted text with its location in the source file."""

    text: str
    page: Optional[int] = None
    label: Optional[str] = None


class ChunkDraft(BaseModel):
    ordinal: int
    text: str
    page: Optional[int] = None
    section: Optional[str] = None
    char_start: int
    char_end: int


class Workspace(BaseModel):
    id: int
    name: str
    created_at: str


class DocumentRecord(BaseModel):
    id: int
    workspace_id: int
    filename: str
    sha256: str
    size_bytes: int
    stored_path: str
    n_chunks: int = 0
    n_pages: Optional[int] = None
    added_at: str
    updated_at: str


class ChunkRecord(BaseModel):
    id: int
    document_id: int
    workspace_id: int
    ordinal: int
    text: str
    page: Optional[int] = None
    section: Optional[str] = None
    char_start: int
    char_end: int


class Hit(BaseModel):
    chunk: ChunkRecord
    filename: str
    score: float
    semantic_score: Optional[float] = None
    bm25_score: Optional[float] = None
    semantic_rank: Optional[int] = None
    bm25_rank: Optional[int] = None
    rerank_score: Optional[float] = None
    flags: list[str] = Field(default_factory=list)


class RetrievalTrace(BaseModel):
    """Everything the RAG Inspector needs to explain a retrieval."""

    query: str
    mode: Literal["semantic", "bm25", "hybrid"]
    k: int
    semantic: list[Hit] = Field(default_factory=list)
    bm25: list[Hit] = Field(default_factory=list)
    fused: list[Hit] = Field(default_factory=list)
    final: list[Hit] = Field(default_factory=list)
    reranked: bool = False
    doc_filter: Optional[list[int]] = None
    timings_ms: dict[str, float] = Field(default_factory=dict)
    params: dict[str, object] = Field(default_factory=dict)


class Citation(BaseModel):
    label: str  # "S1", "S2", ...
    chunk_id: int
    document_id: int
    filename: str
    page: Optional[int] = None
    section: Optional[str] = None
    excerpt: str
    deleted: bool = False  # True once the source document was removed


class EvidenceAssessment(BaseModel):
    sufficient: bool
    keyword_coverage: float
    top_semantic_score: Optional[float] = None
    reason: str


AnswerStatus = Literal["answered", "abstained", "ungrounded", "error"]


class Answer(BaseModel):
    question: str
    status: AnswerStatus
    text: str
    citations: list[Citation] = Field(default_factory=list)
    invalid_labels: list[str] = Field(default_factory=list)
    unverified_quotes: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    reason: Optional[str] = None
    model: Optional[str] = None
    assessment: Optional[EvidenceAssessment] = None
    trace: Optional[RetrievalTrace] = None
    timings_ms: dict[str, float] = Field(default_factory=dict)
    raw_text: Optional[str] = None


class ImportResult(BaseModel):
    status: Literal["added", "duplicate", "updated", "failed"]
    filename: str
    message: str
    document: Optional[DocumentRecord] = None
    replaced_document_id: Optional[int] = None


class ConsistencyReport(BaseModel):
    workspace_id: int
    embedder_id: str
    n_chunks: int
    n_vectors_db: int
    n_in_vector_index: int
    n_in_lexical_index: int
    missing_vectors: list[int] = Field(default_factory=list)
    missing_in_vector_index: list[int] = Field(default_factory=list)
    orphan_in_vector_index: list[int] = Field(default_factory=list)
    missing_in_lexical_index: list[int] = Field(default_factory=list)
    orphan_in_lexical_index: list[int] = Field(default_factory=list)
    chunk_count_mismatch_docs: list[int] = Field(default_factory=list)
    missing_upload_files: list[int] = Field(default_factory=list)
    note: Optional[str] = None

    @property
    def ok(self) -> bool:
        return not (
            self.missing_vectors
            or self.missing_in_vector_index
            or self.orphan_in_vector_index
            or self.missing_in_lexical_index
            or self.orphan_in_lexical_index
            or self.chunk_count_mismatch_docs
            or self.missing_upload_files
        )
