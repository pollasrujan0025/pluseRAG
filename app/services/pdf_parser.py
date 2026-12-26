"""Pure-Python PDF text extraction and chunking using pypdf."""

from __future__ import annotations

import io
from pathlib import Path

from pypdf import PdfReader

from app.services.fetcher import ReleaseChunk, chunk_markdown, make_chunk_id


def extract_pdf_chunks(filename: str, pdf_bytes: bytes) -> tuple[list[ReleaseChunk], int]:
    """Extract text page-by-page from a PDF and return (chunks, non_empty_page_count)."""
    safe_name = Path(filename).name or "document.pdf"
    reader = PdfReader(io.BytesIO(pdf_bytes))

    chunks: list[ReleaseChunk] = []
    pages_with_text = 0

    for page_num, page in enumerate(reader.pages, start=1):
        page_text = (page.extract_text() or "").strip()
        if not page_text:
            continue

        pages_with_text += 1
        version = f"p.{page_num}"
        text_chunks = chunk_markdown(page_text)

        for idx, chunk_text in enumerate(text_chunks):
            enriched_text = f"[{safe_name} {version}]\n{chunk_text}"
            chunk_id = make_chunk_id(safe_name, version, "pdf", idx, chunk_text)
            chunks.append(
                ReleaseChunk(
                    chunk_id=chunk_id,
                    text=enriched_text,
                    metadata={
                        "source_type": "pdf",
                        "repo": safe_name,
                        "version": version,
                        "published_at": "",
                        "url": "",
                    },
                )
            )

    return chunks, pages_with_text
