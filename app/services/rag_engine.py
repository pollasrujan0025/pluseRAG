"""RAG streaming engine using Gemini and Server-Sent Events."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import AsyncGenerator
from typing import Any

from google.genai import types

from app.config import GENERATION_MODEL
from app.services.vector_store import get_genai_client, search_chunks

SYSTEM_INSTRUCTION = (
    "You are PulseRAG, an accurate release-notes and document assistant. "
    "Answer ONLY using the retrieved GitHub release or uploaded PDF context provided in the prompt. "
    "Do NOT use outside knowledge or invent details, version numbers, or APIs not present in the context. "
    "If the retrieved context does not contain enough information to answer the question, state that clearly. "
    "Cite supporting facts inline using the exact format [source version] "
    "(for example, [fastapi/fastapi 0.115.0] or [notes.pdf p.3])."
)


def _format_sse(event_type: str, payload: dict[str, Any]) -> str:
    """Format a single Server-Sent Event frame with explicit type in JSON payload."""
    body = {"type": event_type, **payload}
    return f"event: {event_type}\ndata: {json.dumps(body, ensure_ascii=False)}\n\n"


def _deduplicate_citations(chunks: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Build unique release citations ordered by retrieval relevance."""
    seen: set[tuple[str, str, str]] = set()
    citations: list[dict[str, str]] = []
    for chunk in chunks:
        repo = str(chunk.get("repo", "")).strip()
        version = str(chunk.get("version", "")).strip()
        url = str(chunk.get("url", "")).strip()
        key = (repo, version, url)
        if not repo or key in seen:
            continue
        seen.add(key)
        citations.append(
            {
                "source_type": str(chunk.get("source_type") or ("github" if url else "pdf")).strip(),
                "repo": repo,
                "version": version,
                "published_at": str(chunk.get("published_at", "")).strip(),
                "url": url,
            }
        )
    return citations


def _build_prompt(question: str, chunks: list[dict[str, Any]]) -> str:
    """Construct the grounded prompt containing numbered release context chunks."""
    context_sections: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        repo = chunk.get("repo", "")
        version = chunk.get("version", "")
        published = (chunk.get("published_at") or "")[:10] or "unknown"
        url = chunk.get("url", "")
        text = chunk.get("text", "")
        source_type = chunk.get("source_type", "github")
        if source_type == "pdf" or not url:
            header = f"--- Context {idx}: [{repo} {version}] (PDF Document) ---"
        else:
            header = f"--- Context {idx}: [{repo} {version}] | Published: {published} | URL: {url} ---"
        context_sections.append(f"{header}\n{text}")

    joined_context = "\n\n".join(context_sections)
    return (
        f"Retrieved Context:\n\n{joined_context}\n\n"
        f"User Question: {question}\n\n"
        "Answer using only the retrieved context above, and include inline [source version] citations."
    )


async def stream_answer(
    question: str,
    repo_filter: str | None = None,
    top_k: int = 6,
) -> AsyncGenerator[str, None]:
    """Retrieve relevant chunks and stream citations, TTFT latency, tokens, and done over SSE."""
    request_start = time.perf_counter()

    try:
        chunks = await asyncio.to_thread(search_chunks, question, repo_filter, top_k)
    except Exception as exc:
        yield _format_sse("citations", {"items": []})
        yield _format_sse("error", {"message": f"Retrieval failed: {exc}"})
        yield _format_sse("done", {"status": "error"})
        return

    citations = _deduplicate_citations(chunks)
    yield _format_sse("citations", {"items": citations})

    if not chunks:
        ttft_ms = int(round((time.perf_counter() - request_start) * 1000.0))
        yield _format_sse("ttft", {"ms": ttft_ms})
        yield _format_sse(
            "token",
            {
                "text": (
                    "No matching release notes are currently indexed"
                    + (f" for `{repo_filter}`." if repo_filter and repo_filter.lower() != "all" else ".")
                    + " Click **Sync Now** to fetch and index the latest GitHub releases."
                )
            },
        )
        yield _format_sse("done", {"status": "complete"})
        return

    prompt = _build_prompt(question, chunks)
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

    def _run_stream() -> None:
        ttft_sent = False
        try:
            client = get_genai_client()
            response_stream = client.models.generate_content_stream(
                model=GENERATION_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    temperature=0.2,
                ),
            )
            for chunk in response_stream:
                text = getattr(chunk, "text", None) or ""
                if not text:
                    continue
                if not ttft_sent:
                    ttft_ms = int(round((time.perf_counter() - request_start) * 1000.0))
                    loop.call_soon_threadsafe(queue.put_nowait, ("ttft", ttft_ms))
                    ttft_sent = True
                loop.call_soon_threadsafe(queue.put_nowait, ("token", text))

            if not ttft_sent:
                ttft_ms = int(round((time.perf_counter() - request_start) * 1000.0))
                loop.call_soon_threadsafe(queue.put_nowait, ("ttft", ttft_ms))
        except Exception as exc:
            loop.call_soon_threadsafe(queue.put_nowait, ("error", str(exc)))
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, ("end", None))

    worker = threading.Thread(target=_run_stream, daemon=True)
    worker.start()

    while True:
        kind, value = await queue.get()
        if kind == "ttft":
            yield _format_sse("ttft", {"ms": value})
        elif kind == "token":
            yield _format_sse("token", {"text": value})
        elif kind == "error":
            yield _format_sse("error", {"message": value})
        elif kind == "end":
            break

    yield _format_sse("done", {"status": "complete"})
