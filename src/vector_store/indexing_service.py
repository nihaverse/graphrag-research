import time

from src.config import get_settings
from src.embeddings.base import EmbeddingProvider
from src.vector_store.faiss_store import (
    FAISSVectorStore,
    VectorSearchResult,
)


class VectorIndexingService:
    """Coordinate embedding generation and FAISS indexing."""

    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        vector_store: FAISSVectorStore,
        batch_size: int | None = None,
        batch_delay_seconds: float | None = None,
    ):
        self.embedding_provider = embedding_provider
        self.vector_store = vector_store
        if batch_size is None:
            batch_size = get_settings().vector_index_batch_size

        if batch_size < 1:
            raise ValueError("Batch size must be at least 1.")

        self.batch_size = batch_size

        if batch_delay_seconds is None:
            batch_delay_seconds = get_settings().vector_index_batch_delay_seconds

        if batch_delay_seconds < 0:
            raise ValueError("Batch delay must be non-negative.")

        self.batch_delay_seconds = batch_delay_seconds

        if embedding_provider.dimensions != vector_store.dimensions:
            raise ValueError("Embedding provider and FAISS dimensions must match.")

    def index_chunks(self, chunks: list) -> int:
        if not chunks:
            return 0

        missing_chunks = [
            chunk for chunk in chunks if not self.vector_store.contains_chunk(chunk.id)
        ]

        if not missing_chunks:
            return 0

        indexed_count = 0

        for start in range(0, len(missing_chunks), self.batch_size):
            batch = missing_chunks[start : start + self.batch_size]

            chunk_ids = [chunk.id for chunk in batch]
            texts = [chunk.text for chunk in batch]

            embeddings = self.embedding_provider.embed_documents(texts)

            self.vector_store.add_embeddings(
                chunk_ids=chunk_ids,
                embeddings=embeddings,
            )

            self.vector_store.save()
            indexed_count += len(batch)

            if (
                start + self.batch_size < len(missing_chunks)
                and self.batch_delay_seconds > 0
            ):
                time.sleep(self.batch_delay_seconds)

        return indexed_count

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[VectorSearchResult]:
        """Embed a query and retrieve similar chunks."""

        query_embedding = self.embedding_provider.embed_query(query)

        return self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k,
        )
