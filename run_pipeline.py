"""Run the complete indexing and evaluation workflow in order."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
STEPS = [
    "01_documents.py",
    "02_preprocessing.py",
    "03_chunking.py",
    "04_vector_representation.py",
    "05_create_chroma_store.py",
    "06_retrieve_context.py",
    "evaluation/evaluate_retrieval.py",
]


def main() -> None:
    subprocess_environment = os.environ.copy()
    subprocess_environment.setdefault("PYTHONUTF8", "1")
    subprocess_environment.setdefault("PYTHONIOENCODING", "utf-8")
    for step in STEPS:
        path = BASE_DIR / step
        print("\n" + "=" * 80)
        print(f"Running: {step}")
        print("=" * 80)
        subprocess.run(
            [sys.executable, str(path)],
            cwd=BASE_DIR,
            check=True,
            env=subprocess_environment,
        )
    print("\nComplete pipeline finished successfully.")


if __name__ == "__main__":
    main()
