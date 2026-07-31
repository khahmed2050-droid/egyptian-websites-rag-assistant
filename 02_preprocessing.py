"""Step 2: clean Arabic website documents while preserving the original text."""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "data" / "documents.json"
OUTPUT_FILE = BASE_DIR / "data" / "documents_clean.json"
EXPECTED_DOCUMENTS = 140

_ARABIC_DIACRITICS = re.compile(
    r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]"
)
_HORIZONTAL_SPACES = re.compile(r"[ \t\f\v]+")
_ALEF_AND_YA_TRANSLATION = str.maketrans(
    {"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي"}
)


def preprocess_text(text: str) -> str:
    """Apply the approved deterministic Arabic normalization pipeline."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not text.strip():
        raise ValueError("text must not be empty")

    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = _ARABIC_DIACRITICS.sub("", cleaned)
    cleaned = cleaned.replace("ـ", "")
    cleaned = cleaned.translate(_ALEF_AND_YA_TRANSLATION)

    normalized_lines: list[str] = []
    previous_blank = False
    for raw_line in cleaned.splitlines():
        line = _HORIZONTAL_SPACES.sub(" ", raw_line).strip()
        if line:
            normalized_lines.append(line)
            previous_blank = False
        elif normalized_lines and not previous_blank:
            normalized_lines.append("")
            previous_blank = True

    result = "\n".join(normalized_lines).strip()
    result = re.sub(r"\n{3,}", "\n\n", result)
    if not result:
        raise ValueError("preprocessing produced an empty text")
    return result


def load_documents(path: Path = INPUT_FILE) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Input documents file was not found: {path}")
    with path.open("r", encoding="utf-8") as file:
        documents = json.load(file)
    if not isinstance(documents, list) or not documents:
        raise ValueError("documents.json must contain a non-empty JSON list")
    return documents


def build_clean_documents(documents: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    clean_documents: list[dict[str, Any]] = []
    stats = {
        "documents_processed": 0,
        "invalid_documents": 0,
        "characters_before": 0,
        "characters_after": 0,
        "removed_diacritics": 0,
        "removed_tatweel": 0,
        "normalized_alef": 0,
        "normalized_alef_maqsura": 0,
    }

    for position, document in enumerate(documents, start=1):
        raw_text = document.get("text")
        if not isinstance(raw_text, str) or not raw_text.strip():
            stats["invalid_documents"] += 1
            raise ValueError(f"Document {position} has an empty or invalid text field")

        stats["characters_before"] += len(raw_text)
        stats["removed_diacritics"] += len(_ARABIC_DIACRITICS.findall(raw_text))
        stats["removed_tatweel"] += raw_text.count("ـ")
        stats["normalized_alef"] += sum(raw_text.count(char) for char in "أإآٱ")
        stats["normalized_alef_maqsura"] += raw_text.count("ى")

        clean_text = preprocess_text(raw_text)
        output_document = dict(document)
        output_document.pop("text", None)
        output_document["text_raw"] = raw_text
        output_document["text_clean"] = clean_text
        clean_documents.append(output_document)

        stats["characters_after"] += len(clean_text)
        stats["documents_processed"] += 1

    return clean_documents, stats


def validate_clean_documents(
    original_documents: list[dict[str, Any]], clean_documents: list[dict[str, Any]]
) -> None:
    if len(original_documents) != EXPECTED_DOCUMENTS:
        raise ValueError(
            f"Expected {EXPECTED_DOCUMENTS} input documents, found {len(original_documents)}"
        )
    if len(clean_documents) != len(original_documents):
        raise ValueError("Input/output document counts do not match")

    for original, cleaned in zip(original_documents, clean_documents):
        if cleaned["doc_id"] != original["doc_id"]:
            raise ValueError("Document ordering or IDs changed during preprocessing")
        if cleaned["text_raw"] != original["text"]:
            raise ValueError(f"Raw text changed for {original['doc_id']}")
        if not cleaned["text_clean"].strip():
            raise ValueError(f"Clean text is empty for {original['doc_id']}")
        if preprocess_text(cleaned["text_clean"]) != cleaned["text_clean"]:
            raise ValueError(f"Preprocessing is not idempotent for {original['doc_id']}")
        if cleaned["metadata"] != original["metadata"]:
            raise ValueError(f"Metadata changed for {original['doc_id']}")


def save_clean_documents(documents: list[dict[str, Any]], path: Path = OUTPUT_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(documents, file, ensure_ascii=False, indent=2)


def main() -> None:
    documents = load_documents()
    clean_documents, stats = build_clean_documents(documents)
    validate_clean_documents(documents, clean_documents)
    save_clean_documents(clean_documents)

    print(f"Documents processed: {stats['documents_processed']}")
    print(f"Invalid documents: {stats['invalid_documents']}")
    print(f"Characters before/after: {stats['characters_before']} / {stats['characters_after']}")
    print(f"Removed diacritics: {stats['removed_diacritics']}")
    print(f"Removed tatweel: {stats['removed_tatweel']}")
    print(f"Normalized alef forms: {stats['normalized_alef']}")
    print(f"Normalized alef maqsura: {stats['normalized_alef_maqsura']}")
    print("Validation: PASSED")
    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
