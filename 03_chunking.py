"""Step 3: adaptive semantic chunking for the cleaned Egyptian website documents."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "data" / "documents_clean.json"
OUTPUT_FILE = BASE_DIR / "data" / "chunks.json"

TARGET_CHUNK_WORDS = 60
MIN_CHUNK_WORDS = 35
MAX_CHUNK_WORDS = 85
CHUNK_OVERLAP_WORDS = 15
EXPECTED_DOCUMENTS = 140
EXPECTED_CHUNKS = 1500

SECTION_DEFINITIONS = (
    ("overview_identity", "التعريف والهوية"),
    ("services_metadata", "الخدمات وموضوعات الاسترجاع"),
    ("audience_queries", "الجمهور وأسئلة المستخدم"),
    ("usage_ranking", "الاستخدام والترشيح"),
    ("safety_freshness", "السلامة وحداثة المعلومات"),
    ("evaluation_ground_truth", "التقييم وGround Truth"),
    ("indexing_metadata", "الفهرسة والميتاداتا"),
)


def validate_settings() -> None:
    if MIN_CHUNK_WORDS <= 0:
        raise ValueError("MIN_CHUNK_WORDS must be positive")
    if not MIN_CHUNK_WORDS <= TARGET_CHUNK_WORDS <= MAX_CHUNK_WORDS:
        raise ValueError("Expected MIN <= TARGET <= MAX chunk words")
    if not 0 <= CHUNK_OVERLAP_WORDS < MIN_CHUNK_WORDS:
        raise ValueError("Overlap must be non-negative and smaller than MIN_CHUNK_WORDS")


def load_documents(path: Path = INPUT_FILE) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Input file was not found: {path}")
    with path.open("r", encoding="utf-8") as file:
        documents = json.load(file)
    if not isinstance(documents, list) or not documents:
        raise ValueError("documents_clean.json must contain a non-empty list")
    return documents


def split_long_section(words: list[str]) -> list[list[str]]:
    """Split one semantic section using target windows and a 15-word overlap."""
    if len(words) <= MAX_CHUNK_WORDS:
        return [words]

    chunks: list[list[str]] = []
    step = TARGET_CHUNK_WORDS - CHUNK_OVERLAP_WORDS
    start = 0
    while start < len(words):
        chunk_words = words[start : start + TARGET_CHUNK_WORDS]
        if not chunk_words:
            break
        chunks.append(chunk_words)
        if start + TARGET_CHUNK_WORDS >= len(words):
            break
        start += step
    return chunks


def build_search_text(chunk_text: str, document: dict[str, Any], section_title: str) -> str:
    metadata = document["metadata"]
    topics = "، ".join(metadata.get("retrieval_topics", []))
    parts = [
        document.get("title", ""),
        metadata.get("category_ar", ""),
        metadata.get("category_en", ""),
        section_title,
        topics,
        chunk_text,
    ]
    return " | ".join(str(part).strip() for part in parts if str(part).strip())


def build_chunks(documents: list[dict[str, Any]]) -> list[dict[str, Any]]:
    validate_settings()
    all_chunks: list[dict[str, Any]] = []
    global_chunk_id = 0

    for document in documents:
        text_clean = document.get("text_clean")
        if not isinstance(text_clean, str) or not text_clean.strip():
            raise ValueError(f"{document.get('doc_id')} has an empty text_clean field")

        sections = [section.strip() for section in text_clean.split("\n\n") if section.strip()]
        if len(sections) != len(SECTION_DEFINITIONS):
            raise ValueError(
                f"{document['doc_id']} expected 7 semantic sections, found {len(sections)}"
            )

        chunk_index = 0
        for section_index, (section_text, definition) in enumerate(
            zip(sections, SECTION_DEFINITIONS)
        ):
            section_type, section_title = definition
            section_words = section_text.split()
            section_chunks = split_long_section(section_words)

            for section_chunk_index, chunk_words in enumerate(section_chunks):
                chunk_text = " ".join(chunk_words)
                metadata = document["metadata"]
                record = {
                    "chunk_id": f"{document['doc_id']}_chunk_{chunk_index:03d}",
                    "global_chunk_id": global_chunk_id,
                    "document_id": document["document_id"],
                    "doc_id": document["doc_id"],
                    "chunk_index": chunk_index,
                    "section_index": section_index,
                    "section_chunk_index": section_chunk_index,
                    "section_type": section_type,
                    "section_title": section_title,
                    "title": document["title"],
                    "doc_type": document["doc_type"],
                    "effective_date": document["effective_date"],
                    "is_current": document["is_current"],
                    "chunk_text": chunk_text,
                    "word_count": len(chunk_words),
                    "search_text": build_search_text(chunk_text, document, section_title),
                    "url": metadata.get("url"),
                    "source_url": metadata.get("source_url"),
                    "category_key": metadata.get("category_key"),
                    "category_ar": metadata.get("category_ar"),
                    "category_en": metadata.get("category_en"),
                    "country": metadata.get("country"),
                    "egypt_relation": metadata.get("egypt_relation"),
                    "target_audience": metadata.get("target_audience", []),
                    "retrieval_topics": metadata.get("retrieval_topics", []),
                    "short_summary": metadata.get("short_summary"),
                    "checked_on": metadata.get("checked_on"),
                    "verification_status": metadata.get("verification_status"),
                    "chunking_strategy": "adaptive_semantic",
                }
                all_chunks.append(record)
                global_chunk_id += 1
                chunk_index += 1

    return all_chunks


def validate_chunks(documents: list[dict[str, Any]], chunks: list[dict[str, Any]]) -> None:
    if len(documents) != EXPECTED_DOCUMENTS:
        raise ValueError(f"Expected {EXPECTED_DOCUMENTS} documents, found {len(documents)}")
    if len(chunks) != EXPECTED_CHUNKS:
        raise ValueError(f"Expected {EXPECTED_CHUNKS} chunks, generated {len(chunks)}")

    chunk_ids = [chunk["chunk_id"] for chunk in chunks]
    global_ids = [chunk["global_chunk_id"] for chunk in chunks]
    if len(set(chunk_ids)) != len(chunk_ids):
        raise ValueError("Duplicate chunk_id values found")
    if global_ids != list(range(len(chunks))):
        raise ValueError("global_chunk_id values are not sequential")

    document_ids = {document["doc_id"] for document in documents}
    chunk_document_ids = {chunk["doc_id"] for chunk in chunks}
    if chunk_document_ids != document_ids:
        raise ValueError("Some documents are missing chunks")

    by_document: dict[str, list[dict[str, Any]]] = {}
    for chunk in chunks:
        by_document.setdefault(chunk["doc_id"], []).append(chunk)
        if not chunk["chunk_text"].strip() or not chunk["search_text"].strip():
            raise ValueError(f"Empty chunk/search text in {chunk['chunk_id']}")
        if chunk["word_count"] != len(chunk["chunk_text"].split()):
            raise ValueError(f"word_count mismatch in {chunk['chunk_id']}")
        if not MIN_CHUNK_WORDS <= chunk["word_count"] <= MAX_CHUNK_WORDS:
            raise ValueError(
                f"{chunk['chunk_id']} has {chunk['word_count']} words outside approved bounds"
            )

    for doc_id, doc_chunks in by_document.items():
        indexes = [chunk["chunk_index"] for chunk in doc_chunks]
        if indexes != list(range(len(doc_chunks))):
            raise ValueError(f"Non-sequential chunk_index values for {doc_id}")
        for previous, current in zip(doc_chunks, doc_chunks[1:]):
            if previous["section_index"] != current["section_index"]:
                continue
            if previous["section_chunk_index"] + 1 != current["section_chunk_index"]:
                continue
            previous_words = previous["chunk_text"].split()
            current_words = current["chunk_text"].split()
            if previous_words[-CHUNK_OVERLAP_WORDS:] != current_words[:CHUNK_OVERLAP_WORDS]:
                raise ValueError(f"Overlap validation failed for {current['chunk_id']}")


def save_chunks(chunks: list[dict[str, Any]], path: Path = OUTPUT_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(chunks, file, ensure_ascii=False, indent=2)


def main() -> None:
    documents = load_documents()
    chunks = build_chunks(documents)
    validate_chunks(documents, chunks)
    save_chunks(chunks)

    counts_per_doc = Counter(chunk["doc_id"] for chunk in chunks)
    word_counts = [chunk["word_count"] for chunk in chunks]
    section_counts = Counter(chunk["section_type"] for chunk in chunks)
    print(f"Documents: {len(documents)}")
    print(f"Chunks: {len(chunks)}")
    print(f"Chunks per document: {dict(Counter(counts_per_doc.values()))}")
    print(f"Average chunk words: {sum(word_counts) / len(word_counts):.2f}")
    print(f"Minimum/maximum chunk words: {min(word_counts)} / {max(word_counts)}")
    print(f"Section counts: {dict(section_counts)}")
    print("Validation: PASSED")
    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
