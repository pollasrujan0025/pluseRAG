"""FastAPI entrypoint for PulseRAG."""

from __future__ import annotations

import asyncio
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pypdf.errors import PdfReadError

from app.config import BASE_DIR, TRACKED_REPOS
from app.models import AskRequest, SyncResponse, UploadPDFResponse
from app.services.fetcher import fetch_all_release_chunks
from app.services.pdf_parser import extract_pdf_chunks
from app.services.rag_engine import stream_answer
from app.services.vector_store import count_chunks, list_uploaded_pdfs, upsert_chunks

STATIC_DIR: Path = BASE_DIR / "static"
MAX_PDF_BYTES: int = 10 * 1024 * 1024  # 10 MB

app = FastAPI(
    title="PulseRAG",
    description="Real-time GitHub Release & PDF RAG powered by Gemini and local JSON Vector Store.",
    version="1.0.0",
)

STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def serve_index() -> FileResponse:
    """Serve the PulseRAG frontend single-page application."""
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found")
    return FileResponse(str(index_path))


@app.get("/health")
async def health() -> dict[str, object]:
    """Return service health, indexed chunk count, tracked repos, and uploaded PDFs."""
    indexed = await asyncio.to_thread(count_chunks)
    uploaded_pdfs = await asyncio.to_thread(list_uploaded_pdfs)
    return {
        "status": "ok",
        "indexed_chunks": indexed,
        "tracked_repos": TRACKED_REPOS,
        "uploaded_pdfs": uploaded_pdfs,
    }


@app.post("/sync", response_model=SyncResponse)
async def sync_releases() -> SyncResponse:
    """Fetch latest releases from tracked GitHub repos and index new chunks."""
    chunks, releases_count, errors = await fetch_all_release_chunks(TRACKED_REPOS)

    added = 0
    skipped = 0
    if chunks:
        try:
            added, skipped = await asyncio.to_thread(upsert_chunks, chunks)
        except Exception as exc:
            errors.append(f"Vector store error: {exc}")

    total_indexed = await asyncio.to_thread(count_chunks)
    status = "ok" if not errors else ("partial" if releases_count > 0 or added > 0 else "error")

    return SyncResponse(
        status=status,
        repos_synced=TRACKED_REPOS,
        releases_fetched=releases_count,
        chunks_fetched=len(chunks),
        new_chunks_added=added,
        skipped_duplicates=skipped,
        total_indexed_chunks=total_indexed,
        errors=errors,
    )


@app.post("/upload-pdf", response_model=UploadPDFResponse)
async def upload_pdf(file: UploadFile = File(...)) -> UploadPDFResponse:
    """Extract text page-by-page from an uploaded PDF, chunk, and embed new chunks."""
    raw_name = (file.filename or "").strip()
    safe_name = Path(raw_name).name
    if not safe_name or not safe_name.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only .pdf files are supported.")

    pdf_bytes = await file.read(MAX_PDF_BYTES + 1)
    if len(pdf_bytes) > MAX_PDF_BYTES:
        raise HTTPException(status_code=413, detail="PDF file exceeds the 10 MB size limit.")
    if not pdf_bytes:
        raise HTTPException(status_code=400, detail="Uploaded PDF file is empty.")

    try:
        chunks, pages_processed = await asyncio.to_thread(extract_pdf_chunks, safe_name, pdf_bytes)
    except (PdfReadError, Exception) as exc:
        raise HTTPException(status_code=400, detail=f"Failed to read PDF: {exc}") from exc

    if not chunks:
        raise HTTPException(
            status_code=400,
            detail="No extractable text found in the uploaded PDF.",
        )

    try:
        added, skipped = await asyncio.to_thread(upsert_chunks, chunks)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Embedding/storage failed: {exc}") from exc

    total_indexed = await asyncio.to_thread(count_chunks)
    return UploadPDFResponse(
        status="ok",
        filename=safe_name,
        pages_processed=pages_processed,
        chunks_extracted=len(chunks),
        new_chunks_added=added,
        skipped_duplicates=skipped,
        total_indexed_chunks=total_indexed,
    )


@app.post("/ask-stream")
async def ask_stream(payload: AskRequest) -> StreamingResponse:
    """Stream grounded answers from indexed releases and PDFs via Server-Sent Events."""
    repo_filter = payload.repo_filter.strip() if payload.repo_filter else None
    if repo_filter and repo_filter.lower() == "all":
        repo_filter = None

    return StreamingResponse(
        stream_answer(
            question=payload.question.strip(),
            repo_filter=repo_filter,
            top_k=payload.top_k,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
