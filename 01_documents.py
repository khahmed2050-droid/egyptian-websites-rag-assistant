"""Step 1: Convert the raw Egyptian websites JSONL file into standard RAG documents."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "data" / "source" / "egyptian_websites_raw_140.jsonl"
OUTPUT_FILE = BASE_DIR / "data" / "documents.json"
EXPECTED_DOCUMENTS = 140

REQUIRED_FIELDS = {
    "website_id",
    "category_key",
    "category_ar",
    "category_en",
    "website_name",
    "url",
    "country",
    "egypt_relation",
    "target_audience",
    "retrieval_topics",
    "short_summary",
    "description_ar",
    "word_count",
    "checked_on",
    "source_url",
    "verification_status",
}

METADATA_FIELDS = (
    "website_id",
    "category_key",
    "category_ar",
    "category_en",
    "url",
    "source_url",
    "country",
    "egypt_relation",
    "target_audience",
    "retrieval_topics",
    "short_summary",
    "word_count",
    "checked_on",
    "verification_status",
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load one JSON object per non-empty line with clear line-level errors."""
    if not path.is_file():
        raise FileNotFoundError(f"Input file was not found: {path}")

    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at line {line_number}: {exc.msg}"
                ) from exc

            if not isinstance(record, dict):
                raise TypeError(f"Line {line_number} must contain a JSON object.")
            records.append(record)

    if not records:
        raise ValueError("The input JSONL file contains no records.")
    return records


def validate_raw_records(records: list[dict[str, Any]]) -> None:
    """Validate schema, IDs, text, arrays, and declared word counts."""
    if len(records) != EXPECTED_DOCUMENTS:
        raise ValueError(
            f"Expected {EXPECTED_DOCUMENTS} records, but found {len(records)}."
        )

    seen_ids: set[str] = set()
    for position, record in enumerate(records, start=1):
        missing = sorted(REQUIRED_FIELDS - record.keys())
        if missing:
            raise ValueError(f"Record {position} is missing fields: {missing}")

        website_id = record["website_id"]
        if not isinstance(website_id, str) or not website_id.strip():
            raise ValueError(f"Record {position} has an invalid website_id.")
        if website_id in seen_ids:
            raise ValueError(f"Duplicate website_id found: {website_id}")
        seen_ids.add(website_id)

        text = record["description_ar"]
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"{website_id} has an empty or invalid description_ar.")

        for field in ("target_audience", "retrieval_topics"):
            value = record[field]
            if not isinstance(value, list) or not all(
                isinstance(item, str) and item.strip() for item in value
            ):
                raise ValueError(f"{website_id} has an invalid {field} list.")

        actual_word_count = len(text.split())
        declared_word_count = record["word_count"]
        if declared_word_count != actual_word_count:
            raise ValueError(
                f"{website_id} word_count mismatch: "
                f"declared={declared_word_count}, actual={actual_word_count}."
            )


def build_documents(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Map raw website records to the standard document structure."""
    documents: list[dict[str, Any]] = []

    for document_id, record in enumerate(records, start=1):
        metadata = {field: record[field] for field in METADATA_FIELDS}
        documents.append(
            {
                "document_id": document_id,
                "doc_id": record["website_id"],
                "title": record["website_name"],
                "doc_type": record["category_en"],
                "effective_date": record["checked_on"],
                "is_current": True,
                "text": record["description_ar"],
                "metadata": metadata,
            }
        )

    return documents


def validate_documents(documents: list[dict[str, Any]]) -> None:
    """Validate the generated documents before writing them to disk."""
    if len(documents) != EXPECTED_DOCUMENTS:
        raise ValueError(
            f"Expected {EXPECTED_DOCUMENTS} output documents, "
            f"but generated {len(documents)}."
        )

    document_ids = [document["document_id"] for document in documents]
    doc_ids = [document["doc_id"] for document in documents]

    if document_ids != list(range(1, EXPECTED_DOCUMENTS + 1)):
        raise ValueError("document_id values are not sequential from 1 to 140.")
    if len(set(doc_ids)) != len(doc_ids):
        raise ValueError("Generated documents contain duplicate doc_id values.")

    for document in documents:
        text = document["text"]
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"{document['doc_id']} has an empty output text.")
        if len(text.split()) != document["metadata"]["word_count"]:
            raise ValueError(f"{document['doc_id']} output word_count mismatch.")


def save_documents(documents: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(documents, file, ensure_ascii=False, indent=2)


def main() -> None:
    records = load_jsonl(INPUT_FILE)
    validate_raw_records(records)

    documents = build_documents(records)
    validate_documents(documents)
    save_documents(documents, OUTPUT_FILE)

    sample = documents[0]
    print(f"Input records: {len(records)}")
    print(f"Output documents: {len(documents)}")
    print("Validation: PASSED")
    print(f"Saved to: {OUTPUT_FILE}")
    print("Sample:")
    print(
        json.dumps(
            {
                "document_id": sample["document_id"],
                "doc_id": sample["doc_id"],
                "title": sample["title"],
                "doc_type": sample["doc_type"],
                "word_count": sample["metadata"]["word_count"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
