"""A small persistent cosine vector-store fallback with a Chroma-like interface.

It is used only when the optional chromadb package is unavailable. The project still
prefers real ChromaDB automatically whenever chromadb can be imported.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class CollectionInfo:
    name: str


class LocalCollection:
    def __init__(self, root: Path, name: str, create: bool = False, metadata: dict | None = None):
        self.root = root
        self.name = name
        self.path = root / name
        self.records_file = self.path / "records.json"
        self.embeddings_file = self.path / "embeddings.npy"
        self.config_file = self.path / "collection_config.json"
        if create:
            self.path.mkdir(parents=True, exist_ok=True)
            self._save_config(metadata or {"distance_metric": "cosine"})
            self._save_records([])
            np.save(self.embeddings_file, np.empty((0, 0), dtype=np.float32))
        if not self.path.is_dir():
            raise FileNotFoundError(f"Local collection was not found: {self.path}")

    def _save_config(self, metadata: dict[str, Any]) -> None:
        self.path.mkdir(parents=True, exist_ok=True)
        with self.config_file.open("w", encoding="utf-8") as file:
            json.dump(metadata, file, ensure_ascii=False, indent=2)

    def _load_records(self) -> list[dict[str, Any]]:
        with self.records_file.open("r", encoding="utf-8") as file:
            return json.load(file)

    def _save_records(self, records: list[dict[str, Any]]) -> None:
        with self.records_file.open("w", encoding="utf-8") as file:
            json.dump(records, file, ensure_ascii=False, indent=2)

    def add(
        self,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: list[dict[str, Any]],
    ) -> None:
        if not (len(ids) == len(embeddings) == len(documents) == len(metadatas)):
            raise ValueError("ids, embeddings, documents, and metadatas must have equal lengths")
        old_records = self._load_records()
        existing_ids = {record["id"] for record in old_records}
        duplicates = existing_ids.intersection(ids)
        if duplicates:
            raise ValueError(f"Duplicate IDs already exist: {sorted(duplicates)[:3]}")

        old_embeddings = np.load(self.embeddings_file)
        new_embeddings = np.asarray(embeddings, dtype=np.float32)
        if old_embeddings.size == 0:
            combined_embeddings = new_embeddings
        else:
            if old_embeddings.shape[1] != new_embeddings.shape[1]:
                raise ValueError("Embedding dimensions do not match")
            combined_embeddings = np.vstack([old_embeddings, new_embeddings])

        new_records = [
            {"id": item_id, "document": document, "metadata": metadata}
            for item_id, document, metadata in zip(ids, documents, metadatas)
        ]
        self._save_records(old_records + new_records)
        np.save(self.embeddings_file, combined_embeddings.astype(np.float32))

    def count(self) -> int:
        return len(self._load_records())

    def get(self, ids: list[str] | None = None, limit: int | None = None) -> dict[str, Any]:
        records = self._load_records()
        selected = records
        if ids is not None:
            wanted = set(ids)
            selected = [record for record in records if record["id"] in wanted]
        if limit is not None:
            selected = selected[:limit]
        return {
            "ids": [record["id"] for record in selected],
            "documents": [record["document"] for record in selected],
            "metadatas": [record["metadata"] for record in selected],
        }

    @staticmethod
    def _matches_where(metadata: dict[str, Any], where: dict[str, Any] | None) -> bool:
        if not where:
            return True
        return all(metadata.get(key) == value for key, value in where.items())

    def query(
        self,
        query_embeddings: list[list[float]],
        n_results: int = 5,
        where: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        records = self._load_records()
        embeddings = np.load(self.embeddings_file)
        eligible_indexes = [
            index
            for index, record in enumerate(records)
            if self._matches_where(record["metadata"], where)
        ]
        if not eligible_indexes:
            return {"ids": [[]], "distances": [[]], "documents": [[]], "metadatas": [[]]}

        matrix = embeddings[eligible_indexes]
        query_matrix = np.asarray(query_embeddings, dtype=np.float32)
        all_ids: list[list[str]] = []
        all_distances: list[list[float]] = []
        all_documents: list[list[str]] = []
        all_metadatas: list[list[dict[str, Any]]] = []

        for query_vector in query_matrix:
            similarities = matrix @ query_vector
            order = np.argsort(similarities)[::-1][:n_results]
            selected_indexes = [eligible_indexes[int(index)] for index in order]
            all_ids.append([records[index]["id"] for index in selected_indexes])
            all_distances.append([float(1.0 - similarities[int(index)]) for index in order])
            all_documents.append([records[index]["document"] for index in selected_indexes])
            all_metadatas.append([records[index]["metadata"] for index in selected_indexes])

        return {
            "ids": all_ids,
            "distances": all_distances,
            "documents": all_documents,
            "metadatas": all_metadatas,
        }


class LocalPersistentClient:
    def __init__(self, path: str):
        self.root = Path(path)
        self.root.mkdir(parents=True, exist_ok=True)

    def list_collections(self) -> list[CollectionInfo]:
        return [
            CollectionInfo(path.name)
            for path in self.root.iterdir()
            if path.is_dir() and (path / "records.json").is_file()
        ]

    def delete_collection(self, name: str) -> None:
        import shutil

        path = self.root / name
        if path.exists():
            shutil.rmtree(path)

    def create_collection(
        self,
        name: str,
        metadata: dict[str, Any] | None = None,
        configuration: dict[str, Any] | None = None,
    ) -> LocalCollection:
        config = metadata or configuration or {"distance_metric": "cosine"}
        return LocalCollection(self.root, name, create=True, metadata=config)

    def get_collection(self, name: str) -> LocalCollection:
        return LocalCollection(self.root, name, create=False)
