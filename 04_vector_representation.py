"""Step 4: create real multilingual E5 vector representations for every chunk."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CHUNKS_FILE = DATA_DIR / "chunks.json"
EMBEDDINGS_FILE = DATA_DIR / "chunk_embeddings.npy"
CONFIG_FILE = DATA_DIR / "embedding_config.json"
MODEL_CACHE_DIR = BASE_DIR / ".model_cache"

MODEL_NAME = "intfloat/multilingual-e5-small"
EMBEDDING_DIM = 384
BATCH_SIZE = 32
QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "


def configure_console_utf8() -> None:
    """Prefer UTF-8 output and replace unencodable characters on supported streams."""
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        reconfigure = getattr(stream, "reconfigure", None)
        if not callable(reconfigure):
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError):
            try:
                reconfigure(errors="replace")
            except (OSError, ValueError):
                pass


def safe_print(value: object) -> None:
    """Print text without allowing a console encoding error to terminate the script."""
    text = str(value)
    try:
        print(text)
    except UnicodeEncodeError:
        print(text.encode("ascii", errors="backslashreplace").decode("ascii"))


class SentenceTransformerE5Backend:
    backend_name = "sentence_transformers_e5"

    def __init__(self, model_name: str = MODEL_NAME, batch_size: int = BATCH_SIZE):
        from sentence_transformers import SentenceTransformer

        if model_name != MODEL_NAME:
            raise ValueError(f"Only the required embedding model is supported: {MODEL_NAME}")
        self.model_name = model_name
        self.batch_size = batch_size
        self.model = SentenceTransformer(
            model_name,
            cache_folder=str(MODEL_CACHE_DIR),
        )
        self.dimension = int(self.model.get_sentence_embedding_dimension())
        if self.dimension != EMBEDDING_DIM:
            raise ValueError(
                f"{MODEL_NAME} returned dimension {self.dimension}; expected {EMBEDDING_DIM}"
            )

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        prefixed = [PASSAGE_PREFIX + text for text in texts]
        embeddings = self.model.encode(
            prefixed,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True,
            batch_size=self.batch_size,
        )
        return np.asarray(embeddings, dtype=np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        embedding = self.model.encode(
            [QUERY_PREFIX + query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]
        return np.asarray(embedding, dtype=np.float32)


def load_chunks(path: Path = CHUNKS_FILE) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Chunks file was not found: {path}")
    with path.open("r", encoding="utf-8") as file:
        chunks = json.load(file)
    if not isinstance(chunks, list) or not chunks:
        raise ValueError("chunks.json must contain a non-empty JSON list")
    return chunks


def validate_chunks(chunks: list[dict[str, Any]]) -> None:
    seen_ids: set[str] = set()
    for position, chunk in enumerate(chunks, start=1):
        chunk_id = chunk.get("chunk_id")
        search_text = chunk.get("search_text")
        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise ValueError(f"Chunk {position} has an invalid chunk_id")
        if chunk_id in seen_ids:
            raise ValueError(f"Duplicate chunk_id found: {chunk_id}")
        seen_ids.add(chunk_id)
        if not isinstance(search_text, str) or not search_text.strip():
            raise ValueError(f"{chunk_id} has an empty search_text")


def create_backend(model_name: str = MODEL_NAME) -> SentenceTransformerE5Backend:
    """Create the required E5 backend and propagate any load error."""
    return SentenceTransformerE5Backend(model_name=model_name)


def backend_from_config(config: dict[str, Any]) -> SentenceTransformerE5Backend:
    if config.get("backend") != SentenceTransformerE5Backend.backend_name:
        raise ValueError(
            "embedding_config.json must identify the sentence-transformers E5 backend"
        )
    if config.get("model_name") != MODEL_NAME:
        raise ValueError(f"embedding_config.json must identify {MODEL_NAME}")
    if int(config.get("embedding_dimension", -1)) != EMBEDDING_DIM:
        raise ValueError(f"embedding_config.json must identify {EMBEDDING_DIM} dimensions")
    if config.get("query_prefix") != QUERY_PREFIX:
        raise ValueError(f"embedding_config.json must use query prefix {QUERY_PREFIX!r}")
    if config.get("passage_prefix") != PASSAGE_PREFIX:
        raise ValueError(f"embedding_config.json must use passage prefix {PASSAGE_PREFIX!r}")
    if config.get("normalize_embeddings") is not True:
        raise ValueError("embedding_config.json must require normalized embeddings")
    if config.get("dtype") != "float32":
        raise ValueError("embedding_config.json must identify float32 embeddings")
    return create_backend(model_name=config["model_name"])


def validate_embeddings(embeddings: np.ndarray, expected_rows: int) -> None:
    if not isinstance(embeddings, np.ndarray) or embeddings.ndim != 2:
        raise ValueError("Embeddings must be a two-dimensional numpy array")
    if embeddings.shape[0] != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} embedding rows, got {embeddings.shape[0]}"
        )
    if embeddings.shape[1] != EMBEDDING_DIM:
        raise ValueError(
            f"Expected embedding dimension {EMBEDDING_DIM}, got {embeddings.shape[1]}"
        )
    if embeddings.dtype != np.float32:
        raise ValueError(f"Embeddings must use float32, got {embeddings.dtype}")
    if not np.isfinite(embeddings).all():
        raise ValueError("Embeddings contain NaN or Infinity values")

    norms = np.linalg.norm(embeddings, axis=1)
    nonzero = norms > 0
    if not np.allclose(norms[nonzero], 1.0, atol=1e-3):
        raise ValueError("Non-zero embeddings are not L2-normalized")


def save_outputs(
    embeddings: np.ndarray,
    backend: SentenceTransformerE5Backend,
    chunks: list[dict[str, Any]],
) -> dict[str, Any]:
    embeddings = np.asarray(embeddings, dtype=np.float32)
    EMBEDDINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    np.save(EMBEDDINGS_FILE, embeddings)

    config = {
        "model_name": backend.model_name,
        "backend": backend.backend_name,
        "embedding_dimension": int(embeddings.shape[1]),
        "number_of_chunks": int(embeddings.shape[0]),
        "text_field": "search_text",
        "query_prefix": QUERY_PREFIX,
        "passage_prefix": PASSAGE_PREFIX,
        "normalize_embeddings": True,
        "batch_size": BATCH_SIZE,
        "dtype": str(embeddings.dtype),
        "first_chunk_id": chunks[0]["chunk_id"],
        "last_chunk_id": chunks[-1]["chunk_id"],
    }
    with CONFIG_FILE.open("w", encoding="utf-8") as file:
        json.dump(config, file, ensure_ascii=False, indent=2)
    return config


def main() -> None:
    configure_console_utf8()
    chunks = load_chunks()
    validate_chunks(chunks)
    backend = create_backend()
    search_texts = [chunk["search_text"] for chunk in chunks]

    print(f"Embedding backend: {backend.backend_name}")
    print(f"Embedding model: {backend.model_name}")

    embeddings = backend.encode_passages(search_texts).astype(np.float32)
    validate_embeddings(embeddings, expected_rows=len(chunks))
    config = save_outputs(embeddings, backend, chunks)

    test_query = "ما هو موقع للتسوق عبر الانترنت في مصر؟"
    query_vector = backend.encode_query(test_query)
    scores = embeddings @ query_vector
    top_index = int(np.argmax(scores))

    print(f"Embeddings shape: {embeddings.shape}")
    print(f"Embedding dtype: {embeddings.dtype}")
    safe_print(f"Smoke test query: {test_query}")
    safe_print(
        f"Top chunk: {chunks[top_index]['chunk_id']} | "
        f"{chunks[top_index]['title']} | score={scores[top_index]:.4f}"
    )
    print("Validation: PASSED")
    print(f"Saved embeddings to: {EMBEDDINGS_FILE}")
    print(f"Saved config to: {CONFIG_FILE}")
    print(json.dumps(config, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
