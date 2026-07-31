from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from rag_utils import load_numbered_module


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (PROJECT_DIR / "data" / "documents.json").open(encoding="utf-8") as file:
            cls.documents = json.load(file)
        with (PROJECT_DIR / "data" / "documents_clean.json").open(encoding="utf-8") as file:
            cls.clean_documents = json.load(file)
        with (PROJECT_DIR / "data" / "chunks.json").open(encoding="utf-8") as file:
            cls.chunks = json.load(file)
        cls.embeddings = np.load(PROJECT_DIR / "data" / "chunk_embeddings.npy")
        with (PROJECT_DIR / "data" / "embedding_config.json").open(encoding="utf-8") as file:
            cls.embedding_config = json.load(file)
        with (PROJECT_DIR / "data" / "chroma_store_config.json").open(encoding="utf-8") as file:
            cls.store_config = json.load(file)
        with (PROJECT_DIR / "data" / "runtime_config.json").open(encoding="utf-8") as file:
            cls.runtime_config = json.load(file)

    def test_document_count_and_ids(self):
        self.assertEqual(len(self.documents), 140)
        self.assertEqual(self.documents[0]["doc_id"], "EG-001")
        self.assertEqual(self.documents[-1]["doc_id"], "EG-140")
        self.assertEqual(len({doc["doc_id"] for doc in self.documents}), 140)

    def test_preprocessing_preserves_raw_text(self):
        self.assertEqual(len(self.clean_documents), 140)
        for original, cleaned in zip(self.documents, self.clean_documents):
            self.assertEqual(cleaned["text_raw"], original["text"])
            self.assertTrue(cleaned["text_clean"])
            self.assertEqual(cleaned["metadata"], original["metadata"])

    def test_chunking_exact_output(self):
        self.assertEqual(len(self.chunks), 1500)
        counts = {}
        for chunk in self.chunks:
            counts[chunk["doc_id"]] = counts.get(chunk["doc_id"], 0) + 1
            self.assertGreaterEqual(chunk["word_count"], 35)
            self.assertLessEqual(chunk["word_count"], 85)
            self.assertEqual(chunk["word_count"], len(chunk["chunk_text"].split()))
        self.assertEqual(sum(value == 11 for value in counts.values()), 100)
        self.assertEqual(sum(value == 10 for value in counts.values()), 40)

    def test_embedding_shape_and_values(self):
        self.assertEqual(self.embeddings.shape, (1500, 384))
        self.assertEqual(self.embeddings.dtype, np.float32)
        self.assertTrue(np.isfinite(self.embeddings).all())
        norms = np.linalg.norm(self.embeddings, axis=1)
        self.assertTrue(np.allclose(norms[norms > 0], 1.0, atol=1e-3))
        self.assertEqual(self.embedding_config["number_of_chunks"], 1500)
        self.assertEqual(
            self.embedding_config["model_name"], "intfloat/multilingual-e5-small"
        )
        self.assertEqual(self.embedding_config["backend"], "sentence_transformers_e5")
        self.assertEqual(self.embedding_config["text_field"], "search_text")
        self.assertNotIn("fallback_used", self.embedding_config)

    def test_vector_store_count(self):
        store_module = load_numbered_module("05_create_chroma_store.py", "test_store_module")
        client = store_module.get_client()
        collection = client.get_collection(store_module.COLLECTION_NAME)
        self.assertEqual(collection.count(), 1500)
        self.assertEqual(store_module.configured_distance_metric(collection), "cosine")
        store_module.validate_store(collection, self.chunks, self.embeddings)
        self.assertEqual(self.store_config["vector_store_backend"], "chromadb")
        self.assertEqual(self.store_config["embedding_backend"], "sentence_transformers_e5")

    def test_hybrid_retrieval(self):
        retrieval = load_numbered_module("06_retrieve_context.py", "test_retrieval_module")
        index = retrieval.RetrievalIndex()
        alpha = float(self.runtime_config["hybrid_alpha"])
        results = index.retrieve_hybrid("مواقع لشراء الإلكترونيات في مصر", alpha=alpha, k=5)
        self.assertTrue(results)
        self.assertTrue(all("score" in row for row in results))
        package = retrieval.build_context_package(
            index, "مواقع لشراء الإلكترونيات في مصر", alpha=alpha
        )
        self.assertLessEqual(package["num_sources"], 4)
        self.assertEqual(package["num_sources"], len(package["sources"]))


if __name__ == "__main__":
    unittest.main()
