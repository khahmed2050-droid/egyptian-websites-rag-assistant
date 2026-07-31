"""Step 5: persist chunks and their precomputed E5 embeddings in real ChromaDB."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CHUNKS_FILE = DATA_DIR / "chunks.json"
EMBEDDINGS_FILE = DATA_DIR / "chunk_embeddings.npy"
EMBEDDING_CONFIG_FILE = DATA_DIR / "embedding_config.json"
STORE_CONFIG_FILE = DATA_DIR / "chroma_store_config.json"
CHROMA_PERSIST_DIR = BASE_DIR / "chroma_store"
COLLECTION_NAME = "website_rag_chunks"
ADD_BATCH_SIZE = 200


def get_client(path: Path = CHROMA_PERSIST_DIR):
    import chromadb

    return chromadb.PersistentClient(path=str(path))


def load_inputs() -> tuple[list[dict[str, Any]], np.ndarray, dict[str, Any]]:
    for path in (CHUNKS_FILE, EMBEDDINGS_FILE, EMBEDDING_CONFIG_FILE):
        if not path.is_file():
            raise FileNotFoundError(f"Required input was not found: {path}")

    with CHUNKS_FILE.open("r", encoding="utf-8") as file:
        chunks = json.load(file)
    embeddings = np.load(EMBEDDINGS_FILE)
    with EMBEDDING_CONFIG_FILE.open("r", encoding="utf-8") as file:
        embedding_config = json.load(file)
    return chunks, embeddings, embedding_config


def validate_inputs(
    chunks: list[dict[str, Any]], embeddings: np.ndarray, config: dict[str, Any]
) -> None:
    if not chunks:
        raise ValueError("chunks.json is empty")
    if embeddings.ndim != 2:
        raise ValueError("Embedding matrix must be two-dimensional")
    if len(chunks) != embeddings.shape[0]:
        raise ValueError(
            f"Chunk/embedding mismatch: chunks={len(chunks)}, rows={embeddings.shape[0]}"
        )
    if int(config.get("number_of_chunks", -1)) != len(chunks):
        raise ValueError("embedding_config number_of_chunks does not match chunks.json")
    if int(config.get("embedding_dimension", -1)) != embeddings.shape[1]:
        raise ValueError("embedding_config dimension does not match embeddings.npy")
    if config.get("text_field") != "search_text":
        raise ValueError("Expected embedding source field to be search_text")
    if config.get("model_name") != "intfloat/multilingual-e5-small":
        raise ValueError("Expected intfloat/multilingual-e5-small embeddings")
    if config.get("backend") != "sentence_transformers_e5":
        raise ValueError("Expected the sentence-transformers E5 embedding backend")
    if embeddings.shape[1] != 384:
        raise ValueError(f"Expected 384 embedding dimensions, got {embeddings.shape[1]}")
    if embeddings.dtype != np.float32:
        raise ValueError(f"Expected float32 embeddings, got {embeddings.dtype}")
    if not config.get("normalize_embeddings"):
        raise ValueError("Expected normalized embeddings")
    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain NaN or Infinity")

    chunk_ids = [chunk.get("chunk_id") for chunk in chunks]
    if len(set(chunk_ids)) != len(chunk_ids):
        raise ValueError("Duplicate chunk IDs found")
    for chunk in chunks:
        if not chunk.get("chunk_text"):
            raise ValueError(f"{chunk.get('chunk_id')} has an empty chunk_text")


def build_metadata(chunk: dict[str, Any]) -> dict[str, str | int | float | bool]:
    allowed_fields = (
        "global_chunk_id",
        "document_id",
        "doc_id",
        "chunk_index",
        "section_index",
        "section_chunk_index",
        "section_type",
        "section_title",
        "title",
        "doc_type",
        "effective_date",
        "is_current",
        "word_count",
        "url",
        "source_url",
        "category_key",
        "category_ar",
        "category_en",
        "country",
        "egypt_relation",
        "short_summary",
        "checked_on",
        "verification_status",
        "chunking_strategy",
    )
    metadata: dict[str, str | int | float | bool] = {}
    for field in allowed_fields:
        value = chunk.get(field)
        if value is None or value == "":
            continue
        if isinstance(value, (str, int, float, bool)):
            metadata[field] = value
    return metadata


def _create_collection(client):
    existing = {collection.name for collection in client.list_collections()}
    if COLLECTION_NAME in existing:
        client.delete_collection(COLLECTION_NAME)

    try:
        return client.create_collection(
            name=COLLECTION_NAME,
            configuration={"hnsw": {"space": "cosine"}},
        )
    except (TypeError, ValueError):
        return client.create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )


def create_store(chunks: list[dict[str, Any]], embeddings: np.ndarray):
    CHROMA_PERSIST_DIR.mkdir(parents=True, exist_ok=True)
    client = get_client()
    collection = _create_collection(client)

    ids = [chunk["chunk_id"] for chunk in chunks]
    documents = [chunk["chunk_text"] for chunk in chunks]
    metadatas = [build_metadata(chunk) for chunk in chunks]

    for start in range(0, len(chunks), ADD_BATCH_SIZE):
        end = min(start + ADD_BATCH_SIZE, len(chunks))
        collection.add(
            ids=ids[start:end],
            embeddings=embeddings[start:end].astype(np.float32).tolist(),
            documents=documents[start:end],
            metadatas=metadatas[start:end],
        )
        print(f"Stored {end}/{len(chunks)} chunks")

    return collection


def configured_distance_metric(collection) -> str | None:
    configuration = getattr(collection, "configuration", None)
    if callable(configuration):
        configuration = configuration()
    if hasattr(configuration, "to_json"):
        configuration = configuration.to_json()
    if isinstance(configuration, dict):
        hnsw = configuration.get("hnsw", {})
        if isinstance(hnsw, dict) and hnsw.get("space"):
            return str(hnsw["space"])

    metadata = getattr(collection, "metadata", None) or {}
    if isinstance(metadata, dict) and metadata.get("hnsw:space"):
        return str(metadata["hnsw:space"])
    return None


def validate_store(collection, chunks: list[dict[str, Any]], embeddings: np.ndarray) -> None:
    if collection.count() != len(chunks):
        raise ValueError(
            f"Collection count mismatch: expected {len(chunks)}, got {collection.count()}"
        )

    distance_metric = configured_distance_metric(collection)
    if distance_metric != "cosine":
        raise ValueError(
            f"Collection distance metric must be cosine, got {distance_metric!r}"
        )

    stored = collection.get(include=["documents", "metadatas"])
    stored_ids = stored.get("ids") or []
    stored_documents = stored.get("documents") or []
    stored_metadatas = stored.get("metadatas") or []
    if not (
        len(stored_ids)
        == len(stored_documents)
        == len(stored_metadatas)
        == len(chunks)
    ):
        raise ValueError("Chroma get() did not return every stored record")

    stored_by_id = {
        chunk_id: {"document": document, "metadata": metadata}
        for chunk_id, document, metadata in zip(
            stored_ids, stored_documents, stored_metadatas
        )
    }
    expected_ids = {chunk["chunk_id"] for chunk in chunks}
    if set(stored_by_id) != expected_ids:
        raise ValueError("Stored Chroma IDs do not match chunks.json")
    for chunk in chunks:
        record = stored_by_id[chunk["chunk_id"]]
        if record["document"] != chunk["chunk_text"]:
            raise ValueError(
                f"Stored document mismatch for {chunk['chunk_id']}"
            )
        if record["metadata"] != build_metadata(chunk):
            raise ValueError(
                f"Stored metadata mismatch for {chunk['chunk_id']}"
            )

    first_id = chunks[0]["chunk_id"]
    result = collection.query(
        query_embeddings=[embeddings[0].astype(np.float32).tolist()], n_results=3
    )
    if not result["ids"][0] or result["ids"][0][0] != first_id:
        raise ValueError("Vector-store smoke test did not return the source chunk first")


def save_store_config(
    chunks: list[dict[str, Any]],
    embeddings: np.ndarray,
    embedding_config: dict[str, Any],
) -> dict[str, Any]:
    config = {
        "collection_name": COLLECTION_NAME,
        "persist_directory": "chroma_store",
        "vector_store_backend": "chromadb",
        "distance_metric": "cosine",
        "number_of_records": len(chunks),
        "embedding_model": embedding_config["model_name"],
        "embedding_backend": embedding_config["backend"],
        "embedding_dimension": int(embeddings.shape[1]),
        "document_field": "chunk_text",
        "embedding_source_field": "search_text",
    }
    with STORE_CONFIG_FILE.open("w", encoding="utf-8") as file:
        json.dump(config, file, ensure_ascii=False, indent=2)
    return config


def main() -> None:
    chunks, embeddings, embedding_config = load_inputs()
    validate_inputs(chunks, embeddings, embedding_config)
    collection = create_store(chunks, embeddings)
    validate_store(collection, chunks, embeddings)
    store_config = save_store_config(chunks, embeddings, embedding_config)

    print(f"Collection: {COLLECTION_NAME}")
    print("Vector-store backend: chromadb")
    print(f"Stored records: {collection.count()}")
    print(f"Embedding dimension: {embeddings.shape[1]}")
    print("Validation: PASSED")
    print(f"Store path: {CHROMA_PERSIST_DIR}")
    print(f"Store config: {STORE_CONFIG_FILE}")
    print(json.dumps(store_config, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
