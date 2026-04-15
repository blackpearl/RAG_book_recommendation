"""
ingest.py
---------
Reads scraper/data/books_all.json and upserts all books into Weaviate Embedded.

Flow per book:
  1. Validate (must have title + summary)
  2. Call Ollama /api/embeddings to get vector for the summary
  3. Upsert into Weaviate with the vector passed explicitly

Features:
  - Idempotent: uses wp_post_id as unique key — safe to re-run
  - Batch ingestion for performance
  - Skips books with missing title or summary
  - Reports success/failure counts at the end

Usage:
  python ingest.py
  python ingest.py --input /path/to/books_all.json
"""

import json
import logging
import os
from pathlib import Path

import httpx
import weaviate
from weaviate.classes.query import Filter
from weaviate.util import generate_uuid5
from dotenv import load_dotenv

from schema import create_schema, get_client, COLLECTION_NAME

load_dotenv()

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

OLLAMA_BASE_URL   = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")

DEFAULT_INPUT = Path(__file__).parent.parent / "scraper" / "data" / "books_all.json"
BATCH_SIZE = 50

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Ollama embedding
# ---------------------------------------------------------------------------

def get_embedding(text: str, http: httpx.Client) -> list[float]:
    """
    Call Ollama's /api/embeddings endpoint and return the embedding vector.
    Raises on HTTP error or missing embedding in response.
    """
    response = http.post(
        f"{OLLAMA_BASE_URL}/api/embeddings",
        json={
            "model": OLLAMA_EMBED_MODEL,
            "prompt": text,
        },
        timeout=60,
    )
    response.raise_for_status()
    data = response.json()

    if "embedding" not in data:
        raise ValueError(f"Ollama response missing 'embedding' key: {data}")

    return data["embedding"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_books(input_path: Path) -> list[dict]:
    """Load and validate books from the consolidated JSON file."""
    if not input_path.exists():
        raise FileNotFoundError(
            f"Input file not found: {input_path}\n"
            "Run the scraper first: python scraper/fetcher.py"
        )
    with input_path.open(encoding="utf-8") as f:
        books = json.load(f)
    log.info(f"Loaded {len(books)} books from {input_path}")
    return books


def validate_book(book: dict) -> bool:
    """Return True if the book has the minimum required fields."""
    if not book.get("title", "").strip():
        log.warning(f"Skipping wp_post_id={book.get('wp_post_id')} — missing title.")
        return False
    if not book.get("summary", "").strip():
        log.warning(f"Skipping '{book.get('title')}' — missing summary.")
        return False
    return True


def book_exists(collection, wp_post_id: int) -> bool:
    """Check if a book with this wp_post_id already exists in Weaviate."""
    result = collection.query.fetch_objects(
        filters=Filter.by_property("wp_post_id").equal(wp_post_id),
        limit=1,
    )
    return len(result.objects) > 0


def make_uuid(wp_post_id: int) -> str:
    """Generate a deterministic UUID from the wp_post_id."""
    return generate_uuid5(f"unleashtheyou-book-{wp_post_id}")


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------

def ingest_books(books: list[dict], client: weaviate.WeaviateClient) -> dict:
    """
    Embed each book summary via Ollama and upsert into Weaviate.
    Returns a summary dict with counts.
    """
    collection = client.collections.get(COLLECTION_NAME)

    inserted = 0
    skipped_existing = 0
    skipped_invalid = 0
    failed = 0

    with httpx.Client() as http:
        with collection.batch.fixed_size(batch_size=BATCH_SIZE) as batch:
            for book in books:

                # 1. Validate
                if not validate_book(book):
                    skipped_invalid += 1
                    continue

                wp_post_id = book["wp_post_id"]

                # 2. Idempotency check
                if book_exists(collection, wp_post_id):
                    log.info(f"Already exists: '{book['title']}' — skipping.")
                    skipped_existing += 1
                    continue

                # 3. Generate embedding via Ollama
                try:
                    vector = get_embedding(book["summary"].strip(), http)
                except Exception as e:
                    log.error(f"Embedding failed for '{book['title']}': {e}")
                    failed += 1
                    continue

                # 4. Upsert into Weaviate with explicit vector
                properties = {
                    "title":      book["title"].strip(),
                    "summary":    book["summary"].strip(),
                    "tags":       book.get("tags", []),
                    "url":        book.get("url", ""),
                    "wp_post_id": wp_post_id,
                }

                batch.add_object(
                    properties=properties,
                    uuid=make_uuid(wp_post_id),
                    vector=vector,           # ← manually supplied vector
                )

                inserted += 1
                log.info(f"Queued: '{book['title']}' (wp_post_id={wp_post_id})")

    # Report any batch-level errors
    if hasattr(collection.batch, "failed_objects") and collection.batch.failed_objects:
        failed += len(collection.batch.failed_objects)
        for err in collection.batch.failed_objects:
            log.error(f"Batch error: {err}")

    return {
        "total":            len(books),
        "inserted":         inserted,
        "skipped_existing": skipped_existing,
        "skipped_invalid":  skipped_invalid,
        "failed":           failed,
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Ingest books into Weaviate Embedded")
    parser.add_argument(
        "--input",
        type=str,
        default=str(DEFAULT_INPUT),
        help=f"Path to books_all.json (default: {DEFAULT_INPUT})",
    )
    args = parser.parse_args()

    books = load_books(Path(args.input))

    client = get_client()
    client.connect()

    try:
        create_schema(client)
        summary = ingest_books(books, client)
    finally:
        client.close()

    log.info("=" * 50)
    log.info("Ingestion complete!")
    log.info(f"  Total books      : {summary['total']}")
    log.info(f"  Inserted         : {summary['inserted']}")
    log.info(f"  Skipped (exists) : {summary['skipped_existing']}")
    log.info(f"  Skipped (invalid): {summary['skipped_invalid']}")
    log.info(f"  Failed           : {summary['failed']}")
    log.info("=" * 50)