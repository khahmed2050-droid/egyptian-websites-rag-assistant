"""Step 6: lexical, semantic, and hybrid retrieval plus context packaging."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from rag_utils import load_numbered_module

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CHUNKS_FILE = DATA_DIR / "chunks.json"
EMBEDDING_CONFIG_FILE = DATA_DIR / "embedding_config.json"
STORE_CONFIG_FILE = DATA_DIR / "chroma_store_config.json"
CHROMA_PERSIST_DIR = BASE_DIR / "chroma_store"

DEFAULT_ALPHA = 0.65
DEFAULT_RETRIEVAL_K = 20
DEFAULT_MAX_CONTEXT_CHUNKS = 4
DEFAULT_MAX_CHUNKS_PER_DOCUMENT = 2

_LEXICAL_KEEP_PATTERN = re.compile(r"[^a-zA-Z0-9\u0600-\u06FF\s\-]")
_MULTI_SPACE = re.compile(r"\s+")
_TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9]+|[\u0600-\u06FF]+")


class BM25Index:
    """Small BM25 implementation to keep the project self-contained."""

    def __init__(self, corpus: list[list[str]], k1: float = 1.5, b: float = 0.75):
        if not corpus:
            raise ValueError("BM25 corpus must not be empty")
        self.corpus = corpus
        self.k1 = k1
        self.b = b
        self.document_lengths = np.asarray([len(doc) for doc in corpus], dtype=float)
        self.average_document_length = float(self.document_lengths.mean())
        self.document_frequencies: Counter[str] = Counter()
        self.term_frequencies: list[Counter[str]] = []
        for document in corpus:
            frequencies = Counter(document)
            self.term_frequencies.append(frequencies)
            self.document_frequencies.update(frequencies.keys())
        self.document_count = len(corpus)

    def get_scores(self, query_tokens: list[str]) -> np.ndarray:
        scores = np.zeros(self.document_count, dtype=float)
        if not query_tokens:
            return scores
        for term in query_tokens:
            document_frequency = self.document_frequencies.get(term, 0)
            if document_frequency == 0:
                continue
            idf = math.log(
                1.0 + (self.document_count - document_frequency + 0.5) / (document_frequency + 0.5)
            )
            for index, frequencies in enumerate(self.term_frequencies):
                frequency = frequencies.get(term, 0)
                if frequency == 0:
                    continue
                length_norm = 1.0 - self.b + self.b * (
                    self.document_lengths[index] / self.average_document_length
                )
                denominator = frequency + self.k1 * length_norm
                scores[index] += idf * (frequency * (self.k1 + 1.0)) / denominator
        return scores


def normalize_lexical_text(text: str) -> str:
    if not isinstance(text, str):
        raise TypeError("Lexical text must be a string")
    text = text.lower()
    text = _LEXICAL_KEEP_PATTERN.sub(" ", text)
    return _MULTI_SPACE.sub(" ", text).strip()


def simple_tokenize(text: str) -> list[str]:
    return _TOKEN_PATTERN.findall(normalize_lexical_text(text))


def load_json(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"Required file was not found: {path}")
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def load_collection(store_config: dict[str, Any]):
    if store_config.get("vector_store_backend") != "chromadb":
        raise ValueError("chroma_store_config.json must identify real ChromaDB")
    collection_name = store_config["collection_name"]
    import chromadb

    client = chromadb.PersistentClient(path=str(CHROMA_PERSIST_DIR))
    collection = client.get_collection(collection_name)
    expected_count = int(store_config.get("number_of_records", -1))
    if collection.count() != expected_count:
        raise ValueError(
            f"Chroma collection count mismatch: expected {expected_count}, "
            f"got {collection.count()}"
        )
    return collection


def _min_max_normalize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return values
    minimum = float(values.min())
    maximum = float(values.max())
    if maximum == minimum:
        return np.ones_like(values) if maximum > 0 else np.zeros_like(values)
    return (values - minimum) / (maximum - minimum)


class RetrievalIndex:
    def __init__(self, chunks: list[dict[str, Any]] | None = None):
        self.chunks = chunks if chunks is not None else load_json(CHUNKS_FILE)
        self.embedding_config = load_json(EMBEDDING_CONFIG_FILE)
        self.store_config = load_json(STORE_CONFIG_FILE)
        self._validate_chunks()

        self.preprocessing_module = load_numbered_module(
            "02_preprocessing.py", "rag_preprocessing_module"
        )
        self.vector_module = load_numbered_module(
            "04_vector_representation.py", "rag_vector_module"
        )

        lexical_corpus = [normalize_lexical_text(chunk["search_text"]) for chunk in self.chunks]
        self.tfidf_vectorizer = TfidfVectorizer(ngram_range=(1, 2))
        self.tfidf_matrix = self.tfidf_vectorizer.fit_transform(lexical_corpus)
        tokenized_corpus = [simple_tokenize(text) for text in lexical_corpus]
        self.bm25 = BM25Index(tokenized_corpus)
        self._embedding_backend = None
        self._collection = None

    def _validate_chunks(self) -> None:
        if not isinstance(self.chunks, list) or not self.chunks:
            raise ValueError("chunks.json must contain a non-empty list")
        ids = []
        for chunk in self.chunks:
            for field in ("chunk_id", "doc_id", "title", "chunk_text", "search_text", "url"):
                if not chunk.get(field):
                    raise ValueError(f"Chunk is missing required field: {field}")
            ids.append(chunk["chunk_id"])
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate chunk IDs found")
        expected_records = int(self.store_config.get("number_of_records", -1))
        if expected_records != len(self.chunks):
            raise ValueError("Store configuration does not match chunks.json")
        if self.embedding_config.get("model_name") != "intfloat/multilingual-e5-small":
            raise ValueError("Embedding configuration must use intfloat/multilingual-e5-small")
        if self.embedding_config.get("backend") != "sentence_transformers_e5":
            raise ValueError("Embedding configuration must use sentence-transformers E5")
        if int(self.embedding_config.get("embedding_dimension", -1)) != 384:
            raise ValueError("Embedding configuration must use 384 dimensions")
        if self.store_config.get("vector_store_backend") != "chromadb":
            raise ValueError("Vector-store configuration must use real ChromaDB")
        if self.store_config.get("distance_metric") != "cosine":
            raise ValueError("Vector-store configuration must use cosine distance")

    def clean_query(self, query: str) -> str:
        if not isinstance(query, str):
            raise TypeError("Query must be a string")
        query = query.strip()
        if not query:
            raise ValueError("Query must not be empty")
        if len(query) > 1000:
            raise ValueError("Query must not exceed 1000 characters")
        return self.preprocessing_module.preprocess_text(query)

    def _ensure_semantic_ready(self) -> None:
        if self._embedding_backend is None:
            self._embedding_backend = self.vector_module.backend_from_config(self.embedding_config)
        if self._collection is None:
            self._collection = load_collection(self.store_config)
        dimension = int(self.embedding_config["embedding_dimension"])
        if dimension != int(self.store_config["embedding_dimension"]):
            raise ValueError("Embedding and vector-store dimensions do not match")

    def _records_from_scores(
        self,
        scores: np.ndarray,
        k: int,
        retriever: str,
        minimum_score: float = 0.0,
    ) -> list[dict[str, Any]]:
        if k <= 0:
            raise ValueError("k must be positive")
        order = np.argsort(scores)[::-1]
        results: list[dict[str, Any]] = []
        for index in order:
            score = float(scores[int(index)])
            if score <= minimum_score:
                continue
            record = dict(self.chunks[int(index)])
            record.update({"score": score, "retriever": retriever})
            results.append(record)
            if len(results) >= k:
                break
        return results

    def retrieve_tfidf(self, query: str, k: int = 5) -> list[dict[str, Any]]:
        clean_query = self.clean_query(query)
        query_vector = self.tfidf_vectorizer.transform([normalize_lexical_text(clean_query)])
        scores = (self.tfidf_matrix @ query_vector.T).toarray().ravel()
        return self._records_from_scores(scores, k, "tfidf", minimum_score=0.0)

    def retrieve_bm25(self, query: str, k: int = 5) -> list[dict[str, Any]]:
        clean_query = self.clean_query(query)
        scores = self.bm25.get_scores(simple_tokenize(clean_query))
        return self._records_from_scores(scores, k, "bm25", minimum_score=0.0)

    def retrieve_semantic(self, query: str, k: int = 5) -> list[dict[str, Any]]:
        if k <= 0:
            raise ValueError("k must be positive")
        clean_query = self.clean_query(query)
        self._ensure_semantic_ready()
        query_embedding = self._embedding_backend.encode_query(clean_query)
        if query_embedding.shape[0] != int(self.embedding_config["embedding_dimension"]):
            raise ValueError("Query embedding dimension is incorrect")
        result = self._collection.query(
            query_embeddings=[query_embedding.astype(np.float32).tolist()], n_results=k
        )

        chunk_by_id = {chunk["chunk_id"]: chunk for chunk in self.chunks}
        rows: list[dict[str, Any]] = []
        for chunk_id, distance in zip(result["ids"][0], result["distances"][0]):
            chunk = chunk_by_id.get(chunk_id)
            if chunk is None:
                continue
            row = dict(chunk)
            row.update(
                {
                    "score": float(1.0 - distance),
                    "semantic_score": float(1.0 - distance),
                    "retriever": "semantic",
                }
            )
            rows.append(row)
        return rows

    def retrieve_hybrid(
        self,
        query: str,
        alpha: float = DEFAULT_ALPHA,
        k: int = 5,
        candidate_k: int = DEFAULT_RETRIEVAL_K,
    ) -> list[dict[str, Any]]:
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be between 0 and 1")
        if candidate_k < k:
            raise ValueError("candidate_k must be greater than or equal to k")

        semantic = self.retrieve_semantic(query, k=candidate_k)
        bm25 = self.retrieve_bm25(query, k=candidate_k)
        semantic_map = {row["chunk_id"]: row for row in semantic}
        bm25_map = {row["chunk_id"]: row for row in bm25}
        candidate_ids = list(dict.fromkeys([*semantic_map.keys(), *bm25_map.keys()]))
        if not candidate_ids:
            return []

        semantic_scores = np.asarray(
            [semantic_map.get(chunk_id, {}).get("score", 0.0) for chunk_id in candidate_ids]
        )
        bm25_scores = np.asarray(
            [bm25_map.get(chunk_id, {}).get("score", 0.0) for chunk_id in candidate_ids]
        )
        semantic_norm = _min_max_normalize(semantic_scores)
        bm25_norm = _min_max_normalize(bm25_scores)
        hybrid_scores = alpha * semantic_norm + (1.0 - alpha) * bm25_norm

        chunk_by_id = {chunk["chunk_id"]: chunk for chunk in self.chunks}
        ranked_indexes = np.argsort(hybrid_scores)[::-1]
        results: list[dict[str, Any]] = []
        for position in ranked_indexes:
            position = int(position)
            chunk_id = candidate_ids[position]
            row = dict(chunk_by_id[chunk_id])
            row.update(
                {
                    "score": float(hybrid_scores[position]),
                    "semantic_score": float(semantic_scores[position]),
                    "semantic_score_normalized": float(semantic_norm[position]),
                    "bm25_score": float(bm25_scores[position]),
                    "bm25_score_normalized": float(bm25_norm[position]),
                    "alpha": alpha,
                    "retriever": "hybrid",
                }
            )
            results.append(row)
            if len(results) >= k:
                break
        return results

    def retrieve(self, query: str, retriever: str = "hybrid", **kwargs) -> list[dict[str, Any]]:
        retriever = retriever.lower()
        if retriever == "tfidf":
            return self.retrieve_tfidf(query, k=kwargs.get("k", 5))
        if retriever == "bm25":
            return self.retrieve_bm25(query, k=kwargs.get("k", 5))
        if retriever == "semantic":
            return self.retrieve_semantic(query, k=kwargs.get("k", 5))
        if retriever == "hybrid":
            return self.retrieve_hybrid(
                query,
                alpha=kwargs.get("alpha", DEFAULT_ALPHA),
                k=kwargs.get("k", 5),
                candidate_k=kwargs.get("candidate_k", DEFAULT_RETRIEVAL_K),
            )
        raise ValueError(f"Unknown retriever: {retriever}")


def build_context_package(
    index: RetrievalIndex,
    query: str,
    retriever: str = "hybrid",
    alpha: float = DEFAULT_ALPHA,
    retrieval_k: int = DEFAULT_RETRIEVAL_K,
    max_context_chunks: int = DEFAULT_MAX_CONTEXT_CHUNKS,
    max_chunks_per_document: int = DEFAULT_MAX_CHUNKS_PER_DOCUMENT,
) -> dict[str, Any]:
    if max_context_chunks <= 0 or max_chunks_per_document <= 0:
        raise ValueError("Context limits must be positive")
    if retrieval_k < max_context_chunks:
        raise ValueError("retrieval_k must be at least max_context_chunks")

    candidates = index.retrieve(
        query,
        retriever=retriever,
        alpha=alpha,
        k=retrieval_k,
        candidate_k=max(retrieval_k, DEFAULT_RETRIEVAL_K),
    )

    selected: list[dict[str, Any]] = []
    per_document_counts: Counter[str] = Counter()
    for candidate in candidates:
        if len(selected) >= max_context_chunks:
            break
        doc_id = candidate["doc_id"]
        if per_document_counts[doc_id] >= max_chunks_per_document:
            continue
        selected.append(candidate)
        per_document_counts[doc_id] += 1

    sources: list[dict[str, Any]] = []
    context_parts: list[str] = []
    for rank, row in enumerate(selected, start=1):
        source = {
            "rank": rank,
            "chunk_id": row["chunk_id"],
            "doc_id": row["doc_id"],
            "website_name": row["title"],
            "category_ar": row["category_ar"],
            "category_en": row["category_en"],
            "section_title": row["section_title"],
            "score": round(float(row["score"]), 6),
            "url": row["url"],
            "source_url": row.get("source_url"),
            "checked_on": row.get("checked_on"),
            "chunk_text": row["chunk_text"],
        }
        if "semantic_score" in row:
            source["semantic_score"] = round(float(row["semantic_score"]), 6)
        if "bm25_score" in row:
            source["bm25_score"] = round(float(row["bm25_score"]), 6)
        sources.append(source)
        context_parts.append(
            "\n".join(
                [
                    f"[Source {rank}]",
                    f"Website: {row['title']}",
                    f"Category: {row['category_ar']} / {row['category_en']}",
                    f"Section: {row['section_title']}",
                    f"Checked on: {row.get('checked_on', '')}",
                    f"URL: {row['url']}",
                    f"Content: {row['chunk_text']}",
                ]
            )
        )

    return {
        "query_raw": query,
        "query_clean": index.clean_query(query),
        "retriever": retriever,
        "alpha": alpha if retriever == "hybrid" else None,
        "retrieval_k": retrieval_k,
        "num_candidates": len(candidates),
        "num_sources": len(sources),
        "sources": sources,
        "context_text": "\n\n".join(context_parts),
    }


def unique_documents(results: list[dict[str, Any]], k: int = 3) -> list[dict[str, Any]]:
    """Collapse chunk results to unique websites for document-level evaluation."""
    seen: set[str] = set()
    documents: list[dict[str, Any]] = []
    for result in results:
        if result["doc_id"] in seen:
            continue
        seen.add(result["doc_id"])
        documents.append(result)
        if len(documents) >= k:
            break
    return documents


def main() -> None:
    index = RetrievalIndex()
    test_queries = [
        "ما هي أفضل مواقع التسوق الإلكتروني في مصر؟",
        "أريد موقع لحجز فنادق أو رحلات سياحية",
        "موقع للبحث عن وظائف",
    ]
    print(f"Loaded chunks: {len(index.chunks)}")
    for query in test_queries:
        print("\n" + "=" * 70)
        print(f"Query: {query}")
        for retriever in ("tfidf", "bm25", "semantic", "hybrid"):
            results = index.retrieve(query, retriever=retriever, k=3, alpha=DEFAULT_ALPHA)
            websites = unique_documents(results, k=3)
            print(f"{retriever}: {[(r['title'], round(r['score'], 4)) for r in websites]}")
        package = build_context_package(index, query)
        print(f"Context sources: {package['num_sources']}")
    print("Retrieval smoke tests: PASSED")


if __name__ == "__main__":
    main()
