"""GitHub Releases fetcher and deterministic markdown chunker."""

from __future__ import annotations

import asyncio
import hashlib
import logging
from dataclasses import dataclass
from itertools import zip_longest
from typing import Any

import httpx

logger = logging.getLogger(__name__)

from app.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    GITHUB_TOKEN,
    MAX_RELEASE_BODY_CHARS,
    RELEASES_PER_REPO,
    TRACKED_REPOS,
)


@dataclass(slots=True)
class ReleaseChunk:
    """A single deterministic chunk derived from a GitHub release."""

    chunk_id: str
    text: str
    metadata: dict[str, str]


def chunk_markdown(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split markdown text into ~chunk_size character chunks with overlap."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    text_len = len(cleaned)
    min_step = max(1, chunk_size - overlap)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            # Prefer breaking on a paragraph or line/word boundary near the target end
            window = cleaned[start:end]
            split_at = max(window.rfind("\n\n"), window.rfind("\n"), window.rfind(" "))
            if split_at > chunk_size // 2:
                end = start + split_at

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= text_len:
            break

        next_start = max(start + min_step, end - overlap)
        if next_start <= start:
            next_start = start + min_step
        start = next_start

    return chunks


def make_chunk_id(repo: str, version: str, url: str, index: int, text: str) -> str:
    """Generate a deterministic SHA-256 ID for a release chunk."""
    payload = f"{repo}|{version}|{url}|{index}|{text}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


async def _fetch_repo_releases(
    client: httpx.AsyncClient,
    repo: str,
    per_page: int,
) -> tuple[list[dict[str, Any]], str | None]:
    """Fetch recent releases for a single GitHub repository."""
    url = f"https://api.github.com/repos/{repo}/releases"
    try:
        response = await client.get(url, params={"per_page": per_page})
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, list):
            return [], f"{repo}: unexpected GitHub API response format"
        return data, None
    except httpx.HTTPStatusError as exc:
        return [], f"{repo}: GitHub API returned HTTP {exc.response.status_code}"
    except httpx.HTTPError as exc:
        return [], f"{repo}: network error ({exc})"


def _cap_release_body(body: str, max_chars: int = MAX_RELEASE_BODY_CHARS) -> str:
    """Cap release markdown length cleanly to stay within embedding token budgets."""
    if len(body) <= max_chars:
        return body
    suffix = "\n\n[...truncated]"
    limit = max(1, max_chars - len(suffix))
    window = body[:limit]
    split_at = max(window.rfind("\n\n"), window.rfind("\n"), window.rfind(" "))
    if split_at > limit // 2:
        window = window[:split_at]
    return window.rstrip() + suffix


def interleave_chunks(per_repo_chunks: list[list[ReleaseChunk]]) -> list[ReleaseChunk]:
    """Interleave chunks round-robin across repositories."""
    return [
        chunk
        for round_slice in zip_longest(*per_repo_chunks)
        for chunk in round_slice
        if chunk is not None
    ]


async def fetch_all_release_chunks(
    repos: list[str] | None = None,
    per_page: int = RELEASES_PER_REPO,
    max_body_chars: int = MAX_RELEASE_BODY_CHARS,
) -> tuple[list[ReleaseChunk], int, list[str]]:
    """Fetch latest releases for all tracked repos and split them into chunks."""
    target_repos = repos or TRACKED_REPOS
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "PulseRAG/1.0",
    }
    if GITHUB_TOKEN:
        headers["Authorization"] = f"Bearer {GITHUB_TOKEN}"

    async with httpx.AsyncClient(headers=headers, timeout=20.0, follow_redirects=True) as client:
        results = await asyncio.gather(
            *[_fetch_repo_releases(client, repo, per_page) for repo in target_repos]
        )

    per_repo_chunks: list[list[ReleaseChunk]] = []
    releases_count = 0
    errors: list[str] = []

    for repo, (releases, err) in zip(target_repos, results):
        if err:
            errors.append(err)
            continue

        repo_chunks: list[ReleaseChunk] = []
        repo_releases_count = 0
        for release in releases:
            if release.get("draft"):
                continue

            releases_count += 1
            repo_releases_count += 1
            tag_name = str(release.get("tag_name") or "").strip()
            release_name = str(release.get("name") or "").strip()
            version = tag_name or release_name or "unknown"
            published_at = str(release.get("published_at") or release.get("created_at") or "").strip()
            url = str(release.get("html_url") or f"https://github.com/{repo}/releases").strip()
            title = release_name or tag_name or "unknown"
            body = str(release.get("body") or "").strip()

            if not body or len(body) < 40:
                fallback = f"Release {title} ({tag_name or version})"
                raw_markdown = f"{fallback}\n\n{body}" if body else fallback
            else:
                raw_markdown = _cap_release_body(body, max_body_chars)

            text_chunks = chunk_markdown(raw_markdown)

            for idx, chunk_text in enumerate(text_chunks):
                enriched_text = f"[{repo} {version}] ({published_at[:10] if published_at else 'n/a'})\n{chunk_text}"
                chunk_id = make_chunk_id(repo, version, url, idx, chunk_text)
                repo_chunks.append(
                    ReleaseChunk(
                        chunk_id=chunk_id,
                        text=enriched_text,
                        metadata={
                            "source_type": "github",
                            "repo": repo,
                            "version": version,
                            "published_at": published_at,
                            "url": url,
                        },
                    )
                )

        logger.info(
            "Repo %s: %d releases processed, %d chunks created",
            repo,
            repo_releases_count,
            len(repo_chunks),
        )
        if repo_chunks:
            per_repo_chunks.append(repo_chunks)

    return interleave_chunks(per_repo_chunks), releases_count, errors
