import json
import logging
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

import faiss
import numpy as np

from src.vector_store.exceptions import (
    VectorStoreConfigurationError,
    VectorStoreDimensionError,
    VectorStoreError,
    VectorStorePersistenceError,
)

logger = logging.getLogger(__name__)


@dataclass
class VectorSearchResult:
    """A vector search result associated with a paper chunk."""

    chunk_id: UUID
    score: float


class FAISSVectorStore:
    """Persistent FAISS vector store using cosine similarity."""

    INDEX_FILENAME = "faiss.index"
    MAPPING_FILENAME = "mapping.json"

    def __init__(
        self,
        index_dir: str | Path,
        dimensions: int,
    ):
        if dimensions < 1:
            raise VectorStoreConfigurationError(
                "Embedding dimensions must be positive."
            )

        self.index_dir = Path(index_dir)
        self.dimensions = dimensions

        self.index_path = self.index_dir / self.INDEX_FILENAME
        self.mapping_path = self.index_dir / self.MAPPING_FILENAME

        self.index_dir.mkdir(parents=True, exist_ok=True)

        self.chunk_to_vector_id: dict[str, int] = {}
        self.vector_id_to_chunk: dict[int, str] = {}
        self.next_vector_id = 1

        self.index = faiss.IndexIDMap2(faiss.IndexFlatIP(self.dimensions))

        if self.index_path.exists() or self.mapping_path.exists():
            self._load()

    @staticmethod
    def _normalize_vectors(
        embeddings: list[list[float]],
    ) -> np.ndarray:
        """Convert embeddings to normalized float32 vectors."""

        try:
            vectors = np.asarray(embeddings, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise VectorStoreError(
                "Embeddings must contain valid numeric values."
            ) from exc

        if vectors.ndim != 2:
            raise VectorStoreError("Embeddings must be a two-dimensional array.")

        if not np.isfinite(vectors).all():
            raise VectorStoreError("Embeddings contain non-finite values.")

        norms = np.linalg.norm(vectors, axis=1)

        if np.any(norms == 0):
            raise VectorStoreError("Zero vectors cannot be normalized.")

        return vectors / norms[:, np.newaxis]

    def add_embeddings(
        self,
        chunk_ids: list[UUID | str],
        embeddings: list[list[float]],
    ) -> None:
        """Add or replace embeddings associated with chunk IDs."""

        if len(chunk_ids) != len(embeddings):
            raise VectorStoreError("Chunk ID count must match embedding count.")

        if not chunk_ids:
            return

        normalized_ids = [str(UUID(str(chunk_id))) for chunk_id in chunk_ids]

        if len(set(normalized_ids)) != len(normalized_ids):
            raise VectorStoreError("Duplicate chunk IDs found in the same batch.")

        vectors = self._normalize_vectors(embeddings)

        if vectors.shape[1] != self.dimensions:
            raise VectorStoreDimensionError(
                f"Expected {self.dimensions} dimensions, received {vectors.shape[1]}."
            )

        vector_ids = []

        for chunk_id in normalized_ids:
            existing_id = self.chunk_to_vector_id.get(chunk_id)

            if existing_id is not None:
                vector_ids.append(existing_id)
            else:
                vector_ids.append(self.next_vector_id)
                self.next_vector_id += 1

        existing_vector_ids = [
            vector_id
            for vector_id in vector_ids
            if vector_id in self.vector_id_to_chunk
        ]

        if existing_vector_ids:
            ids_to_remove = np.asarray(
                existing_vector_ids,
                dtype=np.int64,
            )
            self.index.remove_ids(ids_to_remove)

            for vector_id in existing_vector_ids:
                old_chunk_id = self.vector_id_to_chunk.pop(vector_id)
                self.chunk_to_vector_id.pop(old_chunk_id)

        ids_array = np.asarray(vector_ids, dtype=np.int64)

        try:
            self.index.add_with_ids(vectors, ids_array)
        except Exception as exc:
            raise VectorStoreError("Failed to add embeddings to FAISS.") from exc

        for chunk_id, vector_id in zip(
            normalized_ids,
            vector_ids,
            strict=True,
        ):
            self.chunk_to_vector_id[chunk_id] = vector_id
            self.vector_id_to_chunk[vector_id] = chunk_id

        logger.info("Added or updated %s vectors.", len(chunk_ids))

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
    ) -> list[VectorSearchResult]:
        """Search for the most similar chunks."""

        if top_k < 1:
            raise VectorStoreConfigurationError("top_k must be positive.")

        if self.index.ntotal == 0:
            return []

        query_vectors = self._normalize_vectors([query_embedding])

        if query_vectors.shape[1] != self.dimensions:
            raise VectorStoreDimensionError(
                f"Expected {self.dimensions} dimensions, "
                f"received {query_vectors.shape[1]}."
            )

        scores, vector_ids = self.index.search(
            query_vectors,
            min(top_k, self.index.ntotal),
        )

        results = []

        for score, vector_id in zip(
            scores[0],
            vector_ids[0],
            strict=True,
        ):
            if vector_id == -1:
                continue

            chunk_id = self.vector_id_to_chunk.get(int(vector_id))

            if chunk_id is None:
                raise VectorStoreError(
                    "FAISS index and chunk mapping are inconsistent."
                )

            results.append(
                VectorSearchResult(
                    chunk_id=UUID(chunk_id),
                    score=float(score),
                )
            )

        return results

    def save(self) -> None:
        """Persist the FAISS index and its ID mapping."""

        index_temp_path = self.index_path.with_suffix(".tmp")
        mapping_temp_path = self.mapping_path.with_suffix(".tmp")

        mapping = {
            "dimensions": self.dimensions,
            "next_vector_id": self.next_vector_id,
            "chunk_to_vector_id": self.chunk_to_vector_id,
        }

        try:
            faiss.write_index(self.index, str(index_temp_path))

            mapping_temp_path.write_text(
                json.dumps(mapping, indent=2),
                encoding="utf-8",
            )

            index_temp_path.replace(self.index_path)
            mapping_temp_path.replace(self.mapping_path)

        except Exception as exc:
            index_temp_path.unlink(missing_ok=True)
            mapping_temp_path.unlink(missing_ok=True)

            raise VectorStorePersistenceError(
                "Failed to save FAISS vector store."
            ) from exc

    def _load(self) -> None:
        """Load a previously persisted index and mapping."""

        if not self.index_path.exists() or not self.mapping_path.exists():
            raise VectorStorePersistenceError("FAISS index or mapping file is missing.")

        try:
            loaded_index = faiss.read_index(str(self.index_path))

            mapping = json.loads(self.mapping_path.read_text(encoding="utf-8"))

            if mapping["dimensions"] != self.dimensions:
                raise VectorStoreDimensionError(
                    "Persisted index dimensions do not match configuration."
                )

            chunk_to_vector_id = {
                str(chunk_id): int(vector_id)
                for chunk_id, vector_id in mapping["chunk_to_vector_id"].items()
            }

            vector_id_to_chunk = {
                vector_id: chunk_id
                for chunk_id, vector_id in chunk_to_vector_id.items()
            }

            if loaded_index.d != self.dimensions:
                raise VectorStoreDimensionError("FAISS index dimensions are invalid.")

            if loaded_index.ntotal != len(vector_id_to_chunk):
                raise VectorStorePersistenceError(
                    "FAISS index and mapping counts do not match."
                )

            if len(vector_id_to_chunk) != len(chunk_to_vector_id):
                raise VectorStorePersistenceError(
                    "Duplicate vector IDs found in mapping."
                )

            self.index = loaded_index
            self.chunk_to_vector_id = chunk_to_vector_id
            self.vector_id_to_chunk = vector_id_to_chunk
            self.next_vector_id = int(mapping["next_vector_id"])

        except VectorStoreError:
            raise

        except Exception as exc:
            raise VectorStorePersistenceError(
                "Failed to load FAISS vector store."
            ) from exc

    def contains_chunk(self, chunk_id: UUID | str) -> bool:
        """Check whether a chunk already has an indexed embedding."""

        normalized_id = str(UUID(str(chunk_id)))
        return normalized_id in self.chunk_to_vector_id

    @property
    def total_vectors(self) -> int:
        """Return the number of stored vectors."""

        return self.index.ntotal
