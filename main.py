"""
main.py
-------
FastAPI app for the book recommendation chatbot.

On startup:
  - Connects to Weaviate Embedded at WEAVIATE_DATA_PATH
    (must already be populated by running ingest.py first)

Endpoints:
  POST /query   → RAG query, returns answer + source books
  GET  /health  → health check
  GET  /books   → list all books in the database (optional filter by tag)

Usage:
  # 1. Ingest first (one-time)
  python ingestion/ingest.py

  # 2. Start the API
  uvicorn api.main:app --reload --port 8000

  # 3. Chat UI available at:
  open ui/index.html
"""

import logging
import os
from contextlib import asynccontextmanager

import weaviate
from weaviate.embedded import EmbeddedOptions
from weaviate.classes.query import Filter
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from dotenv import load_dotenv
from pathlib import Path
from rag import run_rag_query

load_dotenv()

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

WEAVIATE_DATA_PATH = Path(__file__).parent / "ingestion/.weaviate_data"
COLLECTION_NAME    = "Book"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Weaviate client (shared across requests)
# ---------------------------------------------------------------------------

weaviate_client: weaviate.WeaviateClient | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Start Weaviate Embedded on app startup, shut it down on exit.
    The embedded instance loads persisted data from WEAVIATE_DATA_PATH.
    NOTE: ingest.py must be run before starting the API.
    """
    global weaviate_client

    log.info(f"Connecting to Weaviate Embedded at '{WEAVIATE_DATA_PATH}'...")
    weaviate_client = weaviate.WeaviateClient(
        embedded_options=EmbeddedOptions(
            persistence_data_path=WEAVIATE_DATA_PATH,
        )
    )
    weaviate_client.connect()

    # Verify the Book collection exists
    existing = weaviate_client.collections.list_all()
    if COLLECTION_NAME not in existing:
        log.error(
            f"Collection '{COLLECTION_NAME}' not found in Weaviate. "
            "Please run: python ingestion/ingest.py"
        )
    else:
        collection = weaviate_client.collections.get(COLLECTION_NAME)
        count = collection.aggregate.over_all(total_count=True).total_count
        log.info(f"Weaviate ready. '{COLLECTION_NAME}' collection has {count} books.")

    yield  # app runs here

    log.info("Shutting down Weaviate Embedded...")
    weaviate_client.close()


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Book Recommendation Chatbot",
    description="RAG-powered book recommendations from unleashtheyou.com",
    version="1.0.0",
    lifespan=lifespan,
)

# Allow the chat UI (index.html) to call the API from the browser
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static files from ui/
UI_DIR = Path(__file__).parent / "ui"
app.mount("/ui", StaticFiles(directory=UI_DIR), name="ui")

@app.get("/")
def root():
    """Serve the chat UI."""
    return FileResponse(UI_DIR / "index.html")


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------

class QueryRequest(BaseModel):
    query: str

    model_config = {
        "json_schema_extra": {
            "example": {"query": "books about leadership and mindset"}
        }
    }


class BookResult(BaseModel):
    title:    str
    url:      str
    tags:     list[str]
    distance: float | None


class QueryResponse(BaseModel):
    answer:          str
    books:           list[BookResult]
    filters_applied: list[str]
    is_book_query:   bool


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
def health():
    """Health check — confirms API and Weaviate are running."""
    if weaviate_client is None or not weaviate_client.is_connected():
        raise HTTPException(status_code=503, detail="Weaviate not connected")
    return {"status": "ok", "weaviate": "connected"}


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    """
    Main RAG endpoint.
    Accepts a natural language query and returns:
      - answer: generated book recommendation
      - books: list of source books used as context
      - filters_applied: any tag filters extracted from the query
    """
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    if weaviate_client is None or not weaviate_client.is_connected():
        raise HTTPException(status_code=503, detail="Weaviate not connected.")

    try:
        result = run_rag_query(request.query, weaviate_client)
    except Exception as e:
        log.error(f"RAG query failed: {e}")
        raise HTTPException(status_code=500, detail=f"RAG query failed: {str(e)}")

    return QueryResponse(
        answer=result["answer"],
        books=[BookResult(**b) for b in result["books"]],
        filters_applied=result["filters_applied"],
        is_book_query=result["is_book_query"],
    )


@app.get("/books")
def list_books(tag: str | None = None, limit: int = 50):
    """
    List all books in the database.
    Optionally filter by a single tag (e.g. /books?tag=leadership).
    """
    if weaviate_client is None or not weaviate_client.is_connected():
        raise HTTPException(status_code=503, detail="Weaviate not connected.")

    collection = weaviate_client.collections.get(COLLECTION_NAME)

    weaviate_filter = None
    if tag:
        weaviate_filter = Filter.by_property("tags").contains_any([tag.lower()])

    results = collection.query.fetch_objects(
        filters=weaviate_filter,
        limit=limit,
    )

    books = [
        {
            "title": obj.properties.get("title", ""),
            "url":   obj.properties.get("url", ""),
            "tags":  obj.properties.get("tags", []),
        }
        for obj in results.objects
    ]

    return {"total": len(books), "books": books}