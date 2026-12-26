"""Pydantic request and response schemas for PulseRAG."""

from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    """Payload for streaming a grounded RAG question."""

    question: str = Field(..., min_length=1, max_length=2000, description="User question about indexed releases or PDFs.")
    repo_filter: str | None = Field(default=None, description="Optional repository or PDF filename filter.")
    top_k: int = Field(default=6, ge=1, le=20, description="Maximum number of chunks to retrieve.")


class SyncResponse(BaseModel):
    """Summary returned after syncing GitHub releases into the vector store."""

    status: str = "ok"
    repos_synced: list[str]
    releases_fetched: int
    chunks_fetched: int
    new_chunks_added: int
    skipped_duplicates: int
    total_indexed_chunks: int
    errors: list[str] = Field(default_factory=list)


class UploadPDFResponse(BaseModel):
    """Summary returned after extracting, chunking, and embedding a PDF."""

    status: str = "ok"
    filename: str
    pages_processed: int
    chunks_extracted: int
    new_chunks_added: int
    skipped_duplicates: int
    total_indexed_chunks: int
