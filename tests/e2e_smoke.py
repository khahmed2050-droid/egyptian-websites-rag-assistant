from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from unittest import mock

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from rag_utils import load_numbered_module


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    retrieval = load_numbered_module(
        "06_retrieve_context.py", "e2e_smoke_retrieval"
    )
    prompting = load_numbered_module("07_prompting.py", "e2e_smoke_prompting")
    runtime_config = json.loads(
        (PROJECT_DIR / "data" / "runtime_config.json").read_text(encoding="utf-8")
    )

    assert runtime_config["retriever"] == "hybrid"
    assert runtime_config["prompt_style"] == "strict"
    alpha = float(runtime_config["hybrid_alpha"])
    assert alpha == 0.65

    index = retrieval.RetrievalIndex()
    assert index.embedding_config["model_name"] == "intfloat/multilingual-e5-small"
    assert index.embedding_config["backend"] == "sentence_transformers_e5"
    assert index.store_config["vector_store_backend"] == "chromadb"

    query = "ما أفضل مواقع التسوق الإلكتروني في مصر؟"
    result_counts = {}
    for retriever_name in ("tfidf", "bm25", "semantic", "hybrid"):
        results = index.retrieve(
            query,
            retriever=retriever_name,
            alpha=alpha,
            k=5,
            candidate_k=20,
        )
        assert results, retriever_name
        result_counts[retriever_name] = len(results)

    package = retrieval.build_context_package(
        index,
        query,
        retriever="hybrid",
        alpha=alpha,
        retrieval_k=int(runtime_config["retrieval_k"]),
        max_context_chunks=int(runtime_config["max_context_chunks"]),
        max_chunks_per_document=int(
            runtime_config["max_chunks_per_document"]
        ),
    )
    assert package["num_sources"] == len(package["sources"]) > 0
    assert all(source["url"].startswith("http") for source in package["sources"])

    with mock.patch.dict(os.environ, {"OPENROUTER_API_KEY": ""}):
        missing_key = prompting.generate_answer(query, package, api_key="")
    assert missing_key.status == "configuration_error"

    empty_package = {
        "retriever": "hybrid",
        "num_sources": 0,
        "sources": [],
        "context_text": "",
    }
    with mock.patch.object(prompting, "call_openrouter") as call:
        no_context = prompting.generate_answer(
            "سؤال خارج النطاق",
            empty_package,
            api_key="not-used",
        )
    call.assert_not_called()
    assert no_context.status == "insufficient_context"

    print("end_to_end_smoke=PASSED")
    print(f"hybrid_alpha={alpha}")
    print(
        "retriever_result_counts="
        + ",".join(f"{name}:{count}" for name, count in result_counts.items())
    )
    print(f"context_sources={package['num_sources']}")
    print("missing_key_handled=True")
    print("empty_context_skips_llm=True")


if __name__ == "__main__":
    main()
