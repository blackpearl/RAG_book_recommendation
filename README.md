# RAG Book Recommendation Chatbot

A fully local Retrieval-Augmented Generation (RAG) chatbot that surfaces book suggestions exclusively from a curated, trusted knowledge base. Recommendations are grounded in a custom data source — no hallucinated titles, no external results. All embeddings and generation run via Ollama on your machine, with no external AI APIs.

## How it works

```
User query
    │
    ▼
[Query Classifier]  ← Ollama (llama3.2)
    │ is book query?
    ▼
[Tag Extractor]     ← Ollama (llama3.2)
    │ extracts tags (leadership, mindset, etc.)
    ▼
[Embedder]          ← Ollama (nomic-embed-text)
    │ query vector
    ▼
[Weaviate Search]   ← near_vector + tag filter + unfiltered (merged)
    │ top-k books
    ▼
[Response Generator] ← Ollama (llama3.2)
    │
    ▼
Recommendation
```

## Project structure

```
.
├── scraper/
│   ├── crawler.py          # Discovers all book URLs → books.json (not published — runs once to avoid repeated hits to the source site)
│   └── fetcher.py          # Fetches each book page → data/books_all.json (not published — runs once to avoid repeated hits to the source site)
├── ingestion/
│   ├── schema.py           # Creates the Weaviate 'Book' collection
│   ├── ingest.py           # Embeds books via Ollama and loads into Weaviate
│   └── .weaviate_data/     # Weaviate Embedded persistent storage (auto-created)
├── ui/
│   └── index.html          # Chat UI (served at http://localhost:8000)
├── rag.py                  # RAG pipeline (classify → tag → embed → search → generate)
├── main.py                 # FastAPI server
└── .env                    # Optional config overrides (see below)
```

## Prerequisites

- Python 3.11+
- [Ollama](https://ollama.com) installed and running

Pull the required models:
```bash
ollama pull nomic-embed-text
ollama pull llama3.2
```

## Setup

```bash
pip install httpx beautifulsoup4 weaviate-client python-dotenv fastapi uvicorn "fastapi[standard]"
```

## Run order

### 1. Scrape book URLs
```bash
python scraper/crawler.py
```
Writes `scraper/books.json`.

### 2. Fetch book content
```bash
python scraper/fetcher.py
```
Reads `scraper/books.json`, fetches each page, writes `scraper/data/books_all.json`.

### 3. Ingest into Weaviate
```bash
python ingestion/ingest.py
```
Creates the schema (if needed), embeds each book summary via Ollama, and stores them in Weaviate Embedded at `ingestion/.weaviate_data/`. Safe to re-run — skips books already ingested.

### 4. Start the API
```bash
uvicorn main:app --port 8000
```

Open **http://localhost:8000** in your browser.

## API endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/` | Chat UI |
| `GET` | `/health` | Health check |
| `POST` | `/query` | Book recommendation query |
| `GET` | `/books` | List all books (optional `?tag=leadership`) |

### Example query
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "books about building better habits"}'
```

## Data schema

Each book in the knowledge base must follow this structure. The ingestion pipeline reads from `scraper/data/books_all.json`, which is a JSON array of objects in this format:

```json
[
  {
    "title":      "The 7 Habits of Highly Effective People",
    "summary":    "Full text of the book summary. This field is embedded and drives semantic search.",
    "tags":       ["self-help", "productivity", "mindset"],
    "url":        "https://example.com/books/7-habits",
    "wp_post_id": 1234
  }
]
```

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `title` | string | Yes | Display name of the book |
| `summary` | string | Yes | Full summary text — this is what gets embedded and searched |
| `tags` | string array | No | Genre/topic labels used for tag-filtered search |
| `url` | string | No | Link shown to users in recommendations |
| `wp_post_id` | integer | Yes | Unique identifier used to deduplicate on re-ingestion |

> **Keep this format.** The ingestion and RAG pipeline are built around these exact fields.

### Using a different data source

If your data has a different format, you will need to update the following:

| File | What to change |
|------|---------------|
| `ingestion/schema.py` | `BOOK_PROPERTIES` — add, remove, or rename Weaviate properties to match your fields |
| `ingestion/ingest.py` | `validate_book()` — update required field checks; `ingest_books()` — update the `properties` dict to map your fields |
| `rag.py` | `KNOWN_TAGS` and `TAG_KEYWORDS` — update to reflect your tag vocabulary; `build_rag_prompt()` — update `context_blocks` formatting if fields differ; `search_books()` — update `obj.properties.get(...)` calls to match your field names |
| `main.py` | `BookResult` Pydantic model — add or remove fields returned to the UI |
| `ui/index.html` | `renderBooks()` — update card rendering to display your new fields |

## Configuration

All settings have sensible defaults. Override via a `.env` file:

```env
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_EMBED_MODEL=nomic-embed-text
OLLAMA_GEN_MODEL=llama3.2
```
