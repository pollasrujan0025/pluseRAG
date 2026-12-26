# PulseRAG

A real-time, citation-grounded Retrieval-Augmented Generation (RAG) web application for tracking **GitHub Releases** (`fastapi/fastapi`, `googleapis/python-genai`, `huggingface/transformers`) and querying **uploaded PDF documents**, featuring Server-Sent Events (SSE) token streaming, Time-to-First-Token (TTFT) latency tracking, and an interactive Three.js 3D data-flow frontend.

## Features

- **Pure-Python Persistent Vector Store**: Stores embeddings, chunk text, and metadata atomically in `./chroma_data/vectors.json` with standard-library cosine similarity search (`json`, `math`, `pathlib`) — zero compiled DLL dependencies on Windows.
- **Deterministic SHA-256 Deduplication**: Splits release notes and PDF pages into ~800-character chunks with 120-character overlap, hashing each chunk into a deterministic SHA-256 ID so re-syncing or re-uploading skips duplicates automatically.
- **Rate-Limit-Resilient Embeddings**: Round-robin interleaves chunks across tracked repositories, embeds in small batches (`gemini-embedding-2`) with pacing delays and `429 RESOURCE_EXHAUSTED` retry backoff, and persists incrementally after every batch.
- **PDF Document Ingestion**: Upload `.pdf` files (up to 10 MB) via drag-and-drop or file picker (`POST /upload-pdf`); `pypdf` extracts text page-by-page, indexes each page (`p.1`, `p.2`, ...), and adds the document to the source filter dropdown.
- **Live SSE Streaming & TTFT Telemetry**: Streams grounded answers from `gemini-3.5-flash-lite` over `POST /ask-stream`, emitting retrieved citations first, true end-to-end TTFT latency in milliseconds, progressive tokens, and completion events.
- **Grounded Citations**: Renders clickable GitHub release pills linking directly to release URLs, distinct PDF page badges (`filename.pdf p.3`), and inline `[source version]` citations inside the streamed answer.
- **Obsidian Emerald & Gold 3D UI**: Dark glassmorphism interface over a full-viewport Three.js WebGL particle-wave and vector-connection scene with mouse-responsive parallax, 3D card/pill hover tilt, active speed-boost pulsing during sync/upload/streaming, and `prefers-reduced-motion` support.

## Tech Stack

- **Backend**: Python, FastAPI, Uvicorn, Pydantic, `httpx`, `python-dotenv`, `pypdf`, `python-multipart`
- **AI / Embeddings**: `google-genai` (`gemini-embedding-2` for retrieval embeddings, `gemini-3.5-flash-lite` for grounded streaming)
- **Vector Storage**: Pure-Python persistent JSON vector store (`./chroma_data/vectors.json`)
- **Frontend**: Vanilla ES Modules, CSS Glassmorphism, Three.js (WebGL via CDN import map)

## Project Structure

```text
pulserag/
├── app/
│   ├── __init__.py
│   ├── config.py
│   ├── main.py
│   ├── models.py
│   └── services/
│       ├── __init__.py
│       ├── fetcher.py
│       ├── pdf_parser.py
│       ├── rag_engine.py
│       └── vector_store.py
├── static/
│   ├── index.html
│   ├── styles.css
│   └── app.js
├── .gitignore
├── requirements.txt
└── README.md
```

## Setup (Windows PowerShell)

1. **Create and activate a virtual environment**:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```

3. **Configure environment variables** in `.env` at the project root:
   ```env
   GEMINI_API_KEY=your_gemini_api_key_here
   GITHUB_TOKEN=your_optional_github_pat_here
   CHROMA_DIR=./chroma_data
   ```
   > `GITHUB_TOKEN` is optional for public repositories, though recommended to avoid unauthenticated GitHub API rate limits.

4. **Run the server**:
   ```powershell
   uvicorn app.main:app --reload
   ```
   Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser, click **Sync Now** or drop a `.pdf` file, and start asking questions.

## API Endpoints

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the PulseRAG frontend SPA (`static/index.html`). |
| `GET` | `/health` | Returns service status, total indexed chunks, `tracked_repos`, and `uploaded_pdfs`. |
| `POST` | `/sync` | Fetches the latest 2 releases per tracked GitHub repo, chunks/deduplicates, and embeds new chunks. |
| `POST` | `/upload-pdf` | Accepts a `.pdf` (`multipart/form-data`, max 10 MB), extracts text page-by-page via `pypdf`, and indexes new chunks. |
| `POST` | `/ask-stream` | Retrieves top-k matching chunks (optionally filtered by repo or PDF filename) and streams `citations`, `ttft`, `token`, and `done` SSE events. |
