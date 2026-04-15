"""
rag.py
------
RAG query layer for the book recommendation chatbot.

Flow per query:
  1. Classify query — is it a book recommendation request? If not, reject early.
  2. Extract relevant tags semantically via Ollama (with keyword fallback)
  3. Embed the query via Ollama (nomic-embed-text)
  4. Search Weaviate using near_vector + optional tag filters
  5. Pass top-k results as context to Ollama (llama3.2) for response generation
  6. Return the generated answer + source books

All processing is fully local via Ollama.
"""

import json
import logging
import os

import httpx
import weaviate
from weaviate.classes.query import Filter, MetadataQuery
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

OLLAMA_BASE_URL    = os.getenv("OLLAMA_BASE_URL",    "http://localhost:11434")
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
OLLAMA_GEN_MODEL   = os.getenv("OLLAMA_GEN_MODEL",   "llama3.2")

COLLECTION_NAME = "Book"
TOP_K           = 5      # number of books to retrieve
MAX_DISTANCE    = 0.5    # similarity threshold (lower = more similar)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Valid tag vocabulary — grounded set Ollama must choose from
# ---------------------------------------------------------------------------

KNOWN_TAGS = [
    "coaching",
    "motivation",
    "leadership",
    "life",
    "entrepreneurship",
    "self-help",
    "mindset",
    "productivity",
    "career",
    "finance",
    "inspiration",
]

# Keyword fallback map — used if Ollama tag extraction fails
TAG_KEYWORDS: dict[str, list[str]] = {
    "coaching":         ["coach", "coaching", "mentor", "mentoring"],
    "motivation":       ["motivat", "inspire", "inspiring", "inspiration"],
    "leadership":       ["leader", "leadership", "manage", "management"],
    "life":             ["life", "lifestyle", "living", "personal"],
    "entrepreneurship": ["entrepreneur", "startup", "business", "founder"],
    "self-help":        ["self-help", "self help", "personal growth", "self improvement"],
    "mindset":          ["mindset", "mindfulness", "mental", "think", "thought"],
    "productivity":     ["productiv", "habit", "habits", "routine", "time management"],
    "career":           ["career", "job", "work", "profession", "success"],
    "finance":          ["financ", "money", "wealth", "invest"],
    "inspiration":      ["inspir", "motivat", "uplift", "encourage"],
}

# Polite rejection message shown for non-book queries
REJECTION_MESSAGE = (
    "I'm here specifically to help you find book recommendations from unleashtheyou.com. "
    "Your question doesn't seem to be about finding a book. "
    "Try asking something like:\n"
    "  • \"Books about building better habits\"\n"
    "  • \"What should I read to improve my leadership skills?\"\n"
    "  • \"Recommend books on mindset and motivation\""
)


# ---------------------------------------------------------------------------
# Ollama helpers
# ---------------------------------------------------------------------------

def ollama_generate(prompt: str, http: httpx.Client, timeout: int = 60) -> str:
    """Shared Ollama generate call (non-streaming). Returns raw response text."""
    response = http.post(
        f"{OLLAMA_BASE_URL}/api/generate",
        json={
            "model":  OLLAMA_GEN_MODEL,
            "prompt": prompt,
            "stream": False,
        },
        timeout=timeout,
    )
    response.raise_for_status()
    return response.json().get("response", "").strip()


def get_embedding(text: str, http: httpx.Client) -> list[float]:
    """Generate an embedding vector for the given text via Ollama."""
    response = http.post(
        f"{OLLAMA_BASE_URL}/api/embeddings",
        json={"model": OLLAMA_EMBED_MODEL, "prompt": text},
        timeout=60,
    )
    response.raise_for_status()
    data = response.json()
    if "embedding" not in data:
        raise ValueError(f"Ollama response missing 'embedding': {data}")
    return data["embedding"]


# ---------------------------------------------------------------------------
# Step 1: Query classification — is this a book recommendation query?
# ---------------------------------------------------------------------------

def is_book_recommendation_query(query: str, http: httpx.Client) -> bool:
    """
    Ask Ollama to classify whether the query is a book recommendation request.

    Returns True if the query is asking for book recommendations.
    Returns False for anything else (weather, coding, general chat, etc.).

    Falls back to True on failure — better to let an edge case through
    than to incorrectly reject a valid book query.
    """
    prompt = f"""You are a query classifier for a book recommendation chatbot.

Your job is to decide if the user's query is asking for book recommendations or book suggestions.

A book recommendation query includes:
- Asking for books on a topic (e.g. "books about leadership")
- Asking what to read (e.g. "what should I read to improve my mindset?")
- Asking for suggestions related to personal growth, career, business, etc.
- Any question where a book recommendation would be a helpful answer

NOT a book recommendation query:
- General questions (e.g. "what is the weather?")
- Coding or technical questions
- Personal advice not related to books
- Greetings or small talk
- Questions about the website or chatbot itself

User query: "{query}"

Reply with ONLY a JSON object in this exact format, nothing else:
{{"is_book_query": true}} or {{"is_book_query": false}}"""

    try:
        raw = ollama_generate(prompt, http, timeout=30)

        # Extract JSON from response robustly
        start = raw.find("{")
        end   = raw.rfind("}") + 1
        if start == -1 or end == 0:
            raise ValueError(f"No JSON found in response: {raw}")

        result = json.loads(raw[start:end])
        is_book = bool(result.get("is_book_query", True))
        log.info(f"Query classification: is_book_query={is_book}")
        return is_book

    except Exception as e:
        # Fail open — assume it's a valid book query
        log.warning(f"Query classification failed ({e}), defaulting to True.")
        return True


# ---------------------------------------------------------------------------
# Step 2: Semantic tag extraction with keyword fallback
# ---------------------------------------------------------------------------

def extract_tag_filters_semantic(query: str, http: httpx.Client) -> list[str]:
    """
    Use Ollama to semantically extract relevant tags from the query.
    Ollama is given the known tag vocabulary to pick from — this prevents
    hallucinated tags and grounds extraction in our actual schema.

    Falls back to keyword matching if Ollama fails.
    """
    tags_list = ", ".join(KNOWN_TAGS)

    prompt = f"""You are a tag extractor for a book recommendation system.

Given a user query, identify which of the following tags are relevant:
{tags_list}

Rules:
- Only return tags from the list above — do not invent new ones
- Return an empty list if no tags are relevant
- Be generous — if a tag is loosely related, include it

User query: "{query}"

Reply with ONLY a JSON object in this exact format, nothing else:
{{"tags": ["tag1", "tag2"]}}"""

    try:
        raw = ollama_generate(prompt, http, timeout=30)

        # Extract JSON robustly
        start = raw.find("{")
        end   = raw.rfind("}") + 1
        if start == -1 or end == 0:
            raise ValueError(f"No JSON found in response: {raw}")

        result = json.loads(raw[start:end])
        tags   = [t for t in result.get("tags", []) if t in KNOWN_TAGS]

        log.info(f"Semantic tag extraction: {tags}")
        return tags

    except Exception as e:
        log.warning(f"Semantic tag extraction failed ({e}), falling back to keywords.")
        return _keyword_tag_fallback(query)


def _keyword_tag_fallback(query: str) -> list[str]:
    """Keyword-based tag extraction — used as fallback if Ollama fails."""
    query_lower  = query.lower()
    matched_tags = []

    for tag, keywords in TAG_KEYWORDS.items():
        for kw in keywords:
            if kw in query_lower:
                matched_tags.append(tag)
                break

    log.info(f"Keyword fallback tags: {matched_tags}")
    return matched_tags


# ---------------------------------------------------------------------------
# Step 3: Weaviate vector + filter search
# ---------------------------------------------------------------------------

def search_books(
    query_vector: list[float],
    weaviate_client: weaviate.WeaviateClient,
    tag_filters: list[str] | None = None,
) -> list[dict]:
    """
    Search Weaviate using two passes:
      1. near_vector WITH tag filters (if any) — boosts tag-matched books
      2. near_vector WITHOUT filters — pure semantic search on summary

    Results from both passes are merged, deduplicated by URL,
    sorted by distance ascending, and trimmed to TOP_K.
    """
    collection = weaviate_client.collections.get(COLLECTION_NAME)

    def _query(filters=None) -> list[dict]:
        results = collection.query.near_vector(
            near_vector=query_vector,
            limit=TOP_K,
            distance=MAX_DISTANCE,
            filters=filters,
            return_metadata=MetadataQuery(distance=True),
        )
        return [
            {
                "title":    obj.properties.get("title", ""),
                "summary":  obj.properties.get("summary", ""),
                "tags":     obj.properties.get("tags", []),
                "url":      obj.properties.get("url", ""),
                "distance": round(obj.metadata.distance, 4) if obj.metadata.distance else None,
            }
            for obj in results.objects
        ]

    # Pass 1: filtered search
    filtered_books: list[dict] = []
    if tag_filters:
        weaviate_filter = Filter.by_property("tags").contains_any(tag_filters)
        log.info(f"Pass 1 — tag-filtered search: {tag_filters}")
        filtered_books = _query(filters=weaviate_filter)
        log.info(f"  → {len(filtered_books)} results")

    # Pass 2: pure vector search (no filter)
    log.info("Pass 2 — unfiltered semantic search")
    unfiltered_books = _query(filters=None)
    log.info(f"  → {len(unfiltered_books)} results")

    # Merge: filtered results first (preserve order), then fill from unfiltered
    seen_urls: set[str] = set()
    merged: list[dict] = []
    for book in filtered_books + unfiltered_books:
        url = book["url"]
        if url not in seen_urls:
            seen_urls.add(url)
            merged.append(book)

    # Sort by distance and take top-k
    merged.sort(key=lambda b: b["distance"] if b["distance"] is not None else 1.0)
    top_books = merged[:TOP_K]

    log.info(f"Merged {len(merged)} unique books → returning top {len(top_books)}.")
    return top_books


# ---------------------------------------------------------------------------
# Step 4: RAG prompt + response generation
# ---------------------------------------------------------------------------

def build_rag_prompt(query: str, books: list[dict]) -> str:
    """Build the RAG prompt using retrieved books as context."""
    if not books:
        return (
            f"The user asked: \"{query}\"\n\n"
            "No relevant books were found in the knowledge base. "
            "Politely let the user know and suggest they try a different query."
        )

    context_blocks = []
    for i, book in enumerate(books, 1):
        tags_str = ", ".join(book["tags"]) if book["tags"] else "N/A"
        context_blocks.append(
            f"Book {i}: {book['title']}\n"
            f"Tags: {tags_str}\n"
            f"Summary: {book['summary']}\n"
            f"URL: {book['url']}"
        )

    context = "\n\n---\n\n".join(context_blocks)

    return f"""You are a helpful book recommendation assistant for unleashtheyou.com.
Based on the user's query and the book summaries below, recommend the most relevant books.
Be concise, helpful, and explain WHY each book matches their query.
Always include the book URL so the user can read the full summary.

User query: "{query}"

Available books:
---
{context}
---

Provide a clear, friendly recommendation. If multiple books are relevant, rank them by relevance.
"""


# ---------------------------------------------------------------------------
# Main RAG entry point
# ---------------------------------------------------------------------------

def run_rag_query(
    query: str,
    weaviate_client: weaviate.WeaviateClient,
) -> dict:
    """
    Full RAG pipeline:
      1. Classify query — reject non-book queries early
      2. Extract tags semantically via Ollama (with keyword fallback)
      3. Embed query via Ollama
      4. Search Weaviate (near_vector + tag filters)
      5. Generate response via Ollama
      6. Return answer + source books + metadata

    Returns:
      {
        "answer":          str,
        "books":           list[dict],
        "filters_applied": list[str],
        "is_book_query":   bool,
      }
    """
    log.info(f"RAG query: '{query}'")

    with httpx.Client() as http:

        # Step 1: Classify query
        if not is_book_recommendation_query(query, http):
            log.info("Query rejected — not a book recommendation request.")
            return {
                "answer":          REJECTION_MESSAGE,
                "books":           [],
                "filters_applied": [],
                "is_book_query":   False,
            }

        # Step 2: Semantic tag extraction
        log.info("Extracting tags semantically via Ollama...")
        tag_filters = extract_tag_filters_semantic(query, http)

        # Step 3: Embed the query
        log.info("Generating query embedding via Ollama...")
        query_vector = get_embedding(query, http)

        # Step 4: Search Weaviate
        log.info("Searching Weaviate...")
        books = search_books(query_vector, weaviate_client, tag_filters)

        # Step 5: Generate response
        log.info("Generating response via Ollama...")
        prompt = build_rag_prompt(query, books)
        answer = ollama_generate(prompt, http, timeout=120)

    return {
        "answer":          answer,
        "books":           books,
        "filters_applied": tag_filters,
        "is_book_query":   True,
    }