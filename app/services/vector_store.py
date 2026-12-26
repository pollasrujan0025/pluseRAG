"""Pure-Python persistent JSON vector store backed by Gemini embeddings."""

from __future__ import annotations

import json
import math
import re
import threading
import time
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types

from app.config import BASE_DIR, CHROMA_DIR, EMBED_MODEL, GEMINI_API_KEY
from app.services.fetcher import ReleaseChunk

EMBED_BATCH_SIZE: int = 4
EMBED_DELAY_SECONDS: float = 1.8
EMBED_MAX_RETRIES: int = 3
DEFAULT_RETRY_DELAY_SECONDS: float = 15.0

_RETRY_DELAY_PATTERNS = (
    re.compile(r"""['"]?retryDelay['"]?\s*[:=]\s*['"]?(\d+(?:\.\d+)?)s?['"]?""", re.IGNORECASE),
    re.compile(r"""retry\s+in\s+(\d+(?:\.\d+)?)\s*s""", re.IGNORECASE),
)

_store_lock = threading.Lock()
_records_cache: dict[str, dict[str, Any]] | None = None
_genai_client: genai.Client | None = None


def _resolve_store_file() -> Path:
    """Resolve the persistent vectors.json path inside CHROMA_DIR."""
    base = Path(CHROMA_DIR)
    if not base.is_absolute():
        base = (BASE_DIR / base).resolve()
    base.mkdir(parents=True, exist_ok=True)
    return base / "vectors.json"


def _load_records_unlocked() -> dict[str, dict[str, Any]]:
    """Load vector records from disk into the in-memory cache (caller holds lock)."""
    global _records_cache
    if _records_cache is not None:
        return _records_cache

    store_file = _resolve_store_file()
    if not store_file.exists():
        _records_cache = {}
        return _records_cache

    raw = store_file.read_text(encoding="utf-8").strip()
    if not raw:
        _records_cache = {}
        return _records_cache

    data = json.loads(raw)
    if isinstance(data, dict) and isinstance(data.get("records"), dict):
        _records_cache = data["records"]
    elif isinstance(data, dict):
        _records_cache = data
    else:
        _records_cache = {}
    return _records_cache


def _save_records_unlocked(records: dict[str, dict[str, Any]]) -> None:
    """Persist vector records atomically to vectors.json (caller holds lock)."""
    store_file = _resolve_store_file()
    tmp_file = store_file.with_suffix(".json.tmp")
    payload = json.dumps({"records": records}, ensure_ascii=False)
    tmp_file.write_text(payload, encoding="utf-8")
    tmp_file.replace(store_file)


def get_genai_client() -> genai.Client:
    """Return a cached google-genai client, validating GEMINI_API_KEY."""
    global _genai_client
    if _genai_client is None:
        if not GEMINI_API_KEY:
            raise RuntimeError("GEMINI_API_KEY is not set in .env")
        _genai_client = genai.Client(api_key=GEMINI_API_KEY)
    return _genai_client


def _is_rate_limit_error(exc: Exception) -> bool:
    """Check whether an exception represents a 429 / RESOURCE_EXHAUSTED error."""
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code == 429:
        return True
    msg = str(exc)
    return "429" in msg or "RESOURCE_EXHAUSTED" in msg.upper()


def _parse_retry_delay(exc: Exception) -> float:
    """Extract retryDelay seconds from an API exception or fall back to 15s."""
    candidates = [str(exc)]
    details = getattr(exc, "details", None)
    if details is not None:
        candidates.append(str(details))

    for text in candidates:
        for pattern in _RETRY_DELAY_PATTERNS:
            match = pattern.search(text)
            if match:
                seconds = float(match.group(1))
                return max(1.0, min(seconds + 0.5, 120.0))

    return DEFAULT_RETRY_DELAY_SECONDS


def _embed_texts(texts: list[str], task_type: str) -> list[list[float]]:
    """Embed a list of texts using gemini-embedding-2 with 429 retry backoff."""
    client = get_genai_client()
    last_exc: Exception | None = None

    for attempt in range(EMBED_MAX_RETRIES + 1):
        try:
            response = client.models.embed_content(
                model=EMBED_MODEL,
                contents=texts,
                config=types.EmbedContentConfig(task_type=task_type),
            )
            if not response.embeddings:
                raise RuntimeError("Gemini embedding response returned no embeddings")
            return [list(emb.values) for emb in response.embeddings]
        except Exception as exc:
            last_exc = exc
            if not _is_rate_limit_error(exc) or attempt >= EMBED_MAX_RETRIES:
                raise
            wait_seconds = _parse_retry_delay(exc)
            time.sleep(wait_seconds)

    if last_exc is not None:
        raise last_exc
    raise RuntimeError("Embedding failed unexpectedly")


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two embedding vectors."""
    if not vec_a or len(vec_a) != len(vec_b):
        return -1.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return -1.0
    return dot / (norm_a * norm_b)


def count_chunks() -> int:
    """Return total number of indexed release chunks in the local store."""
    with _store_lock:
        return len(_load_records_unlocked())


def upsert_chunks(chunks: list[ReleaseChunk], batch_size: int = EMBED_BATCH_SIZE) -> tuple[int, int]:
    """Embed and upsert only new chunks incrementally into vectors.json."""
    if not chunks:
        return 0, 0

    unique_by_id: dict[str, ReleaseChunk] = {}
    for chunk in chunks:
        unique_by_id.setdefault(chunk.chunk_id, chunk)

    with _store_lock:
        records = _load_records_unlocked()
        new_chunks = [c for cid, c in unique_by_id.items() if cid not in records]

    if not new_chunks:
        return 0, len(chunks)

    effective_batch_size = max(1, batch_size)
    added = 0
    total_batches = (len(new_chunks) + effective_batch_size - 1) // effective_batch_size

    for batch_idx in range(total_batches):
        start = batch_idx * effective_batch_size
        batch = new_chunks[start : start + effective_batch_size]
        texts = [c.text for c in batch]
        embeddings = _embed_texts(texts, task_type="RETRIEVAL_DOCUMENT")

        # Save incrementally after every small batch so partial progress survives quota errors
        with _store_lock:
            records = _load_records_unlocked()
            for chunk, embedding in zip(batch, embeddings):
                if chunk.chunk_id not in records:
                    records[chunk.chunk_id] = {
                        "id": chunk.chunk_id,
                        "embedding": embedding,
                        "text": chunk.text,
                        "metadata": {
                            "source_type": chunk.metadata.get("source_type", "github"),
                            "repo": chunk.metadata.get("repo", ""),
                            "version": chunk.metadata.get("version", ""),
                            "published_at": chunk.metadata.get("published_at", ""),
                            "url": chunk.metadata.get("url", ""),
                        },
                    }
                    added += 1
            _save_records_unlocked(records)

        if batch_idx + 1 < total_batches:
            time.sleep(EMBED_DELAY_SECONDS)

    return added, len(chunks) - added


def list_uploaded_pdfs() -> list[str]:
    """Return sorted unique filenames of uploaded PDFs in the local store."""
    with _store_lock:
        records = _load_records_unlocked()
        names = {
            str(meta.get("repo", "")).strip()
            for record in records.values()
            for meta in [record.get("metadata") or {}]
            if meta.get("source_type") == "pdf" and str(meta.get("repo", "")).strip()
        }
    return sorted(names)


def search_chunks(
    query: str,
    repo_filter: str | None = None,
    top_k: int = 6,
) -> list[dict[str, Any]]:
    """Cosine similarity search over indexed release chunks with optional repo filter."""
    normalized_filter = (repo_filter or "").strip().lower()
    filter_repo = (
        normalized_filter
        if normalized_filter and normalized_filter != "all"
        else None
    )

    with _store_lock:
        records = _load_records_unlocked()
        candidates = [
            record
            for record in records.values()
            if not filter_repo
            or str((record.get("metadata") or {}).get("repo") or "").strip().lower() == filter_repo
        ]

    if not candidates:
        return []

    query_embedding = _embed_texts([query], task_type="RETRIEVAL_QUERY")[0]

    scored: list[tuple[float, dict[str, Any]]] = []
    for record in candidates:
        embedding = record.get("embedding") or []
        sim = _cosine_similarity(query_embedding, embedding)
        scored.append((sim, record))

    scored.sort(key=lambda item: item[0], reverse=True)
    limit = max(1, top_k)

    hits: list[dict[str, Any]] = []
    for sim, record in scored[:limit]:
        meta = record.get("metadata") or {}
        hits.append(
            {
                "id": record.get("id", ""),
                "text": record.get("text", ""),
                "source_type": meta.get("source_type", "github" if meta.get("url") else "pdf"),
                "repo": meta.get("repo", ""),
                "version": meta.get("version", ""),
                "published_at": meta.get("published_at", ""),
                "url": meta.get("url", ""),
                "score": float(sim),
                "distance": float(1.0 - sim),
            }
        )
    return hits
