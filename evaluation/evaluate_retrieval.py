"""Offline evaluation for retrieval, alpha tuning, context experiments, and prompt comparison."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from statistics import mean
from typing import Any

PROJECT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
GROUND_TRUTH_FILE = Path(__file__).resolve().parent / "ground_truth.json"
RUNTIME_CONFIG_FILE = PROJECT_DIR / "data" / "runtime_config.json"

import sys
sys.path.insert(0, str(PROJECT_DIR))

from rag_utils import load_numbered_module

retrieval_module = load_numbered_module("06_retrieve_context.py", "evaluation_retrieval")
prompting_module = load_numbered_module("07_prompting.py", "evaluation_prompting")

K = 3
ALPHA_VALUES = [0.20, 0.35, 0.50, 0.65, 0.80]
RETRIEVERS = ["tfidf", "bm25", "semantic", "hybrid"]


def load_ground_truth() -> list[dict[str, Any]]:
    with GROUND_TRUTH_FILE.open("r", encoding="utf-8") as file:
        rows = json.load(file)
    if len(rows) < 10:
        raise ValueError("Ground truth must contain at least 10 queries")
    if len({row["query_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate query IDs found in ground truth")
    return rows


def document_results(index, query: str, retriever: str, alpha: float, k: int = K) -> list[dict[str, Any]]:
    chunk_results = index.retrieve(
        query,
        retriever=retriever,
        alpha=alpha,
        k=30,
        candidate_k=30,
    )
    return retrieval_module.unique_documents(chunk_results, k=k)


def query_metrics(retrieved_ids: list[str], relevant_ids: list[str], k: int = K) -> dict[str, float]:
    retrieved = retrieved_ids[:k]
    relevant = set(relevant_ids)
    hits = [doc_id for doc_id in retrieved if doc_id in relevant]
    precision = len(hits) / k
    recall = len(set(hits)) / len(relevant) if relevant else 0.0
    hit_rate = 1.0 if hits else 0.0
    reciprocal_rank = 0.0
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant:
            reciprocal_rank = 1.0 / rank
            break
    return {
        "precision_at_3": precision,
        "recall_at_3": recall,
        "hit_rate_at_3": hit_rate,
        "mrr": reciprocal_rank,
    }


def aggregate_metrics(rows: list[dict[str, Any]]) -> dict[str, float]:
    return {
        "precision_at_3": mean(row["precision_at_3"] for row in rows),
        "recall_at_3": mean(row["recall_at_3"] for row in rows),
        "hit_rate_at_3": mean(row["hit_rate_at_3"] for row in rows),
        "mrr": mean(row["mrr"] for row in rows),
    }


def evaluate_retriever(index, ground_truth, retriever: str, alpha: float) -> tuple[list[dict], dict]:
    details = []
    for item in ground_truth:
        results = document_results(index, item["query"], retriever, alpha, k=K)
        retrieved_ids = [result["doc_id"] for result in results]
        metrics = query_metrics(retrieved_ids, item["relevant_website_ids"])
        details.append(
            {
                **item,
                "retriever": retriever,
                "alpha": alpha if retriever == "hybrid" else None,
                "retrieved_website_ids": retrieved_ids,
                "retrieved_titles": [result["title"] for result in results],
                **metrics,
            }
        )
    return details, aggregate_metrics(details)


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            serializable = {
                key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value
                for key, value in row.items()
            }
            writer.writerow(serializable)


def save_json(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)


def choose_best(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return max(
        rows,
        key=lambda row: (
            row["mrr"],
            row["hit_rate_at_3"],
            row["recall_at_3"],
            row["precision_at_3"],
        ),
    )


def context_experiments(index, best_alpha: float) -> list[dict[str, Any]]:
    queries = [
        {"experiment_id": "C1", "type": "direct_website", "query": "ما معلومات موقع جوميا مصر؟"},
        {"experiment_id": "C2", "type": "category", "query": "ما مواقع البحث عن وظائف داخل مصر؟"},
        {"experiment_id": "C3", "type": "paraphrase", "query": "عايز مكان ألاقي عليه شقق للبيع أو الإيجار"},
        {"experiment_id": "C4", "type": "recommendations", "query": "رشح لي مواقع مصرية لشراء الإلكترونيات"},
        {"experiment_id": "C5", "type": "out_of_scope", "query": "ما حالة الطقس غدا؟"},
    ]
    outputs = []
    for experiment in queries:
        package = retrieval_module.build_context_package(
            index,
            experiment["query"],
            retriever="hybrid",
            alpha=best_alpha,
            retrieval_k=20,
            max_context_chunks=4,
            max_chunks_per_document=2,
        )
        outputs.append({**experiment, **package})
    return outputs


def offline_prompt_demo(style: str, package: dict[str, Any]) -> str:
    sources = package.get("sources", [])
    if not sources:
        return "لم أجد معلومات كافية في قاعدة المواقع للإجابة عن هذا السؤال."
    first = sources[0]
    if style == "weak":
        return f"يمكنك استخدام {first['website_name']}، فهو موقع مناسب لهذا النوع من الخدمات."
    if style == "better":
        return (
            f"يمكن البدء بموقع {first['website_name']} لأنه مرتبط بالمجال المطلوب حسب السياق المسترجع "
            f"[Source 1]. راجع الرابط الرسمي للتفاصيل المتغيرة."
        )
    return (
        f"وفق المعلومات المسترجعة، يعد {first['website_name']} خيارا مرتبطا بالسؤال المطروح "
        f"[Source 1]. المعلومات المتغيرة مثل الأسعار أو المواعيد يجب التحقق منها في الموقع الرسمي."
    )


def prompt_comparison(index, best_alpha: float) -> dict[str, Any]:
    query = "رشح لي موقعا مصريا لشراء أجهزة إلكترونية"
    package = retrieval_module.build_context_package(index, query, alpha=best_alpha)
    comparison = []
    api_key = os.getenv("OPENROUTER_API_KEY", "")
    for style in ("weak", "better", "strict"):
        messages = prompting_module.build_messages(query, package, style=style)
        result = prompting_module.generate_answer(
            query,
            package,
            style=style,
            api_key=api_key or None,
        )
        if result.status == "configuration_error":
            output = offline_prompt_demo(style, package)
            output_mode = "offline_deterministic_demonstration"
        else:
            output = result.answer
            output_mode = "openrouter"
        comparison.append(
            {
                "style": style,
                "system_prompt": messages[0]["content"],
                "user_prompt": messages[1]["content"],
                "output": output,
                "output_mode": output_mode,
                "api_status": result.status,
                "api_error": result.error,
            }
        )
    return {"query": query, "context_package": package, "comparisons": comparison}


def failure_analysis(best_details: list[dict[str, Any]]) -> list[dict[str, Any]]:
    failed = [row for row in best_details if row["hit_rate_at_3"] == 0]
    if len(failed) >= 3:
        selected = failed[:3]
        case_type = "real_failure"
    else:
        selected = sorted(
            best_details,
            key=lambda row: (row["mrr"], row["precision_at_3"], row["recall_at_3"]),
        )[:3]
        case_type = "weak_or_partial_case"

    analyses = []
    for row in selected:
        expected = set(row["relevant_website_ids"])
        retrieved = set(row["retrieved_website_ids"])
        if not expected.intersection(retrieved):
            layer = "retrieval"
            reason = "No manually relevant website appeared in the top three results."
            fix = "Improve search_text terms or add representative paraphrases to retrieval_topics."
        elif row["mrr"] < 1.0:
            layer = "retrieval_ranking"
            reason = "A relevant website was retrieved but did not rank first."
            fix = "Review hybrid alpha and the balance between website-name and category metadata."
        else:
            layer = "coverage"
            reason = "The first result was relevant, but the top-three set covered only part of the ground truth."
            fix = "Increase candidate diversity or evaluate at a larger K for broad recommendation queries."
        analyses.append(
            {
                "case_type": case_type,
                "query_id": row["query_id"],
                "query": row["query"],
                "correct_websites": row["relevant_website_ids"],
                "retrieved_websites": row["retrieved_website_ids"],
                "failure_layer": layer,
                "failure_reason": reason,
                "proposed_fix": fix,
                "metrics": {
                    "precision_at_3": row["precision_at_3"],
                    "recall_at_3": row["recall_at_3"],
                    "hit_rate_at_3": row["hit_rate_at_3"],
                    "mrr": row["mrr"],
                },
            }
        )
    return analyses


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ground_truth = load_ground_truth()
    index = retrieval_module.RetrievalIndex()

    alpha_rows = []
    alpha_details: dict[float, list[dict]] = {}
    for alpha in ALPHA_VALUES:
        details, metrics = evaluate_retriever(index, ground_truth, "hybrid", alpha)
        alpha_details[alpha] = details
        alpha_rows.append({"alpha": alpha, **metrics})
    best_alpha_row = choose_best(alpha_rows)
    best_alpha = float(best_alpha_row["alpha"])

    metric_rows = []
    all_details = []
    best_hybrid_details = alpha_details[best_alpha]
    for retriever in RETRIEVERS:
        if retriever == "hybrid":
            details = best_hybrid_details
            metrics = aggregate_metrics(details)
        else:
            details, metrics = evaluate_retriever(index, ground_truth, retriever, best_alpha)
        metric_rows.append(
            {
                "retriever": retriever,
                "alpha": best_alpha if retriever == "hybrid" else None,
                **metrics,
            }
        )
        all_details.extend(details)

    best_retriever_row = choose_best(metric_rows)
    contexts = context_experiments(index, best_alpha)
    prompts = prompt_comparison(index, best_alpha)
    failures = failure_analysis(best_hybrid_details)

    write_csv(all_details, OUTPUT_DIR / "retrieval_results.csv")
    write_csv(metric_rows, OUTPUT_DIR / "metrics_summary.csv")
    write_csv(alpha_rows, OUTPUT_DIR / "alpha_comparison.csv")
    save_json(contexts, OUTPUT_DIR / "context_experiments.json")
    save_json(prompts, OUTPUT_DIR / "prompt_comparison.json")
    save_json(failures, OUTPUT_DIR / "error_analysis.json")

    runtime_config = {
        "retriever": "hybrid",
        "best_retriever_by_metrics": best_retriever_row["retriever"],
        "hybrid_alpha": best_alpha,
        "retrieval_k": 20,
        "max_context_chunks": 4,
        "max_chunks_per_document": 2,
        "prompt_style": "strict",
        "evaluation_queries": len(ground_truth),
        "evaluation_k": K,
        "selection_priority": ["mrr", "hit_rate_at_3", "recall_at_3", "precision_at_3"],
        "metrics": metric_rows,
    }
    save_json(runtime_config, RUNTIME_CONFIG_FILE)

    print(f"Evaluation queries: {len(ground_truth)}")
    print(f"Best hybrid alpha: {best_alpha}")
    print(f"Best retriever by metrics: {best_retriever_row['retriever']}")
    for row in metric_rows:
        print(
            f"{row['retriever']}: P@3={row['precision_at_3']:.3f}, "
            f"R@3={row['recall_at_3']:.3f}, Hit@3={row['hit_rate_at_3']:.3f}, MRR={row['mrr']:.3f}"
        )
    print(f"Context experiments: {len(contexts)}")
    print(f"Prompt styles compared: {len(prompts['comparisons'])}")
    print(f"Failure/weak cases analyzed: {len(failures)}")
    print(f"Outputs saved to: {OUTPUT_DIR}")
    print(f"Runtime config saved to: {RUNTIME_CONFIG_FILE}")


if __name__ == "__main__":
    main()
