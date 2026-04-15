"""
schema.py
---------
Defines and creates the Weaviate 'Book' collection.

Weaviate  : Embedded (no Docker needed)
Vectorizer: none — vectors are generated manually via Ollama and passed directly
Generative: none — RAG generation handled in the API layer via Ollama

Run this once before ingestion to set up the schema.
Safe to re-run — skips creation if the collection already exists.

Prerequisites:
  - Ollama running locally:        ollama serve
  - nomic-embed-text pulled:       ollama pull nomic-embed-text
  - llama3.2 pulled:               ollama pull llama3.2

Usage:
  python schema.py           # create schema
  python schema.py --reset   # wipe and recreate (destroys all data)
"""

import logging
from pathlib import Path


import weaviate
from weaviate.classes.config import (
    Configure,
    DataType,
    Property,
    Tokenization,
)
from weaviate.embedded import EmbeddedOptions
WEAVIATE_DATA_PATH = Path(__file__).parent / ".weaviate_data"

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

COLLECTION_NAME = "Book"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Schema definition
# ---------------------------------------------------------------------------

BOOK_PROPERTIES = [
    Property(
        name="title",
        data_type=DataType.TEXT,
        description="Title of the book",
        tokenization=Tokenization.LOWERCASE,
        skip_vectorization=True,
    ),
    Property(
        name="summary",
        data_type=DataType.TEXT,
        description="Full summary of the book — vector generated via Ollama",
        tokenization=Tokenization.WORD,
        skip_vectorization=True,  # we pass the vector manually
    ),
    Property(
        name="tags",
        data_type=DataType.TEXT_ARRAY,
        description="Genre/topic tags extracted from the book page",
        tokenization=Tokenization.LOWERCASE,
        skip_vectorization=True,
    ),
    Property(
        name="url",
        data_type=DataType.TEXT,
        description="Canonical URL of the book summary page",
        skip_vectorization=True,
        index_filterable=False,
        index_searchable=False,
    ),
    Property(
        name="wp_post_id",
        data_type=DataType.INT,
        description="WordPress post ID — used as unique key for upserts",
        skip_vectorization=True,
    ),
]


# ---------------------------------------------------------------------------
# Client factory
# ---------------------------------------------------------------------------

def get_client() -> weaviate.WeaviateClient:
    """
    Return a Weaviate Embedded client.
    Starts automatically and persists data to WEAVIATE_DATA_PATH.
    """
    return weaviate.WeaviateClient(
        embedded_options=EmbeddedOptions(
            persistence_data_path=WEAVIATE_DATA_PATH,
        )
    )


# ---------------------------------------------------------------------------
# Create / delete collection
# ---------------------------------------------------------------------------

def create_schema(client: weaviate.WeaviateClient) -> None:
    """
    Create the Book collection with vectorizer=none.
    Vectors are supplied manually at ingest time from Ollama.
    Skips if already exists.
    """
    existing = client.collections.list_all()

    if COLLECTION_NAME in existing:
        log.info(f"Collection '{COLLECTION_NAME}' already exists — skipping creation.")
        return

    log.info(f"Creating collection '{COLLECTION_NAME}' (vectorizer=none)...")

    client.collections.create(
        name=COLLECTION_NAME,
        description="Book summaries from unleashtheyou.com",
        properties=BOOK_PROPERTIES,
        # No vectorizer — we push vectors directly from Ollama
        vectorizer_config=Configure.Vectorizer.none(),
    )

    log.info(f"Collection '{COLLECTION_NAME}' created successfully.")


def delete_schema(client: weaviate.WeaviateClient) -> None:
    """Delete the Book collection. Use with caution — destroys all data."""
    existing = client.collections.list_all()
    if COLLECTION_NAME not in existing:
        log.info(f"Collection '{COLLECTION_NAME}' does not exist — nothing to delete.")
        return

    client.collections.delete(COLLECTION_NAME)
    log.info(f"Collection '{COLLECTION_NAME}' deleted.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Manage Weaviate Book schema")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete and recreate the collection (WARNING: destroys all data)",
    )
    args = parser.parse_args()

    client = get_client()
    client.connect()

    try:
        if args.reset:
            log.warning("--reset flag detected. Deleting existing collection...")
            delete_schema(client)
        create_schema(client)
        log.info("Schema setup complete.")
    finally:
        client.close()