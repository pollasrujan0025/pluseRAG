"""Application configuration loaded from environment variables."""

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(dotenv_path=BASE_DIR / ".env", override=False)

GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()
GITHUB_TOKEN: str = os.getenv("GITHUB_TOKEN", "").strip()
CHROMA_DIR: str = os.getenv("CHROMA_DIR", "./chroma_data").strip() or "./chroma_data"

TRACKED_REPOS: list[str] = [
    "fastapi/fastapi",
    "googleapis/python-genai",
    "huggingface/transformers",
]

COLLECTION_NAME: str = "pulserag_releases"
EMBED_MODEL: str = "gemini-embedding-2"
GENERATION_MODEL: str = "gemini-3.5-flash-lite"

RELEASES_PER_REPO: int = 2
MAX_RELEASE_BODY_CHARS: int = 4000
CHUNK_SIZE: int = 800
CHUNK_OVERLAP: int = 120
