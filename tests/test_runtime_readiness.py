from __future__ import annotations

import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

from streamlit.testing.v1 import AppTest

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from rag_utils import load_numbered_module


class _FakeIndex:
    def clean_query(self, query: str) -> str:
        return query.strip()

    def retrieve(self, query: str, **kwargs):
        return [
            {
                "chunk_id": "EG-001_chunk_000",
                "doc_id": "EG-001",
                "title": "Jumia Egypt",
                "category_ar": "التجارة الإلكترونية",
                "category_en": "E-Commerce",
                "section_title": "التعريف والهوية",
                "score": 0.91,
                "url": "https://www.jumia.com.eg/",
                "source_url": "https://www.jumia.com.eg/",
                "checked_on": "2026-07-01",
                "chunk_text": "محتوى مسترجع للاختبار.",
            }
        ]


class RuntimeReadinessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.retrieval = load_numbered_module(
            "06_retrieve_context.py", "runtime_readiness_retrieval"
        )

    def test_context_sources_come_from_retrieved_metadata(self):
        package = self.retrieval.build_context_package(
            _FakeIndex(),
            "اختبار",
            retriever="hybrid",
            alpha=0.65,
            retrieval_k=3,
            max_context_chunks=1,
            max_chunks_per_document=1,
        )
        self.assertEqual(package["num_sources"], 1)
        source = package["sources"][0]
        self.assertEqual(source["website_name"], "Jumia Egypt")
        self.assertEqual(source["url"], "https://www.jumia.com.eg/")
        self.assertEqual(source["chunk_id"], "EG-001_chunk_000")
        self.assertIn("[Source 1]", package["context_text"])

    def test_store_errors_propagate_without_local_fallback(self):
        config = {
            "vector_store_backend": "chromadb",
            "collection_name": "website_rag_chunks",
            "number_of_records": 1500,
        }
        with mock.patch(
            "chromadb.PersistentClient",
            side_effect=RuntimeError("synthetic missing store"),
        ):
            with self.assertRaisesRegex(RuntimeError, "synthetic missing store"):
                self.retrieval.load_collection(config)

    def test_invalid_model_configuration_is_rejected(self):
        with (PROJECT_DIR / "data" / "chunks.json").open(encoding="utf-8") as file:
            chunks = json.load(file)
        index = object.__new__(self.retrieval.RetrievalIndex)
        index.chunks = chunks
        index.embedding_config = {
            "model_name": "invalid/model",
            "backend": "sentence_transformers_e5",
            "embedding_dimension": 384,
        }
        index.store_config = {
            "number_of_records": len(chunks),
            "vector_store_backend": "chromadb",
            "distance_metric": "cosine",
        }
        with self.assertRaisesRegex(ValueError, "intfloat/multilingual-e5-small"):
            index._validate_chunks()

    def test_streamlit_loads_once_and_handles_empty_query(self):
        with mock.patch.dict(
            os.environ,
            {"HF_HUB_OFFLINE": "1", "OPENROUTER_API_KEY": ""},
        ):
            app = AppTest.from_file(str(PROJECT_DIR / "streamlit_app.py")).run(
                timeout=120
            )
            self.assertFalse(app.exception)
            initial_warnings = len(app.warning)
            app.text_area[0].set_value("")
            app.button[0].click().run(timeout=120)
            self.assertFalse(app.exception)
            self.assertGreater(len(app.warning), initial_warnings)

    def test_streamlit_runtime_is_cached_and_never_rebuilds_index(self):
        source = (PROJECT_DIR / "streamlit_app.py").read_text(encoding="utf-8")
        self.assertIn("@st.cache_resource", source)
        self.assertIn('retriever=config.get("retriever", "hybrid")', source)
        self.assertIn("st.link_button", source)
        self.assertNotIn("04_vector_representation.py", source)
        self.assertNotIn("05_create_chroma_store.py", source)


if __name__ == "__main__":
    unittest.main()
