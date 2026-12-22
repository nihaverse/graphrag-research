from dataclasses import dataclass

from src.storage.models.chunk import Chunk
from src.storage.repositories.chunk_repository import ChunkRepository
from src.vector_store.indexing_service import VectorIndexingService


@dataclass
class RetrievedChunk:
    """A database chunk with its vector similarity score."""

    chunk: Chunk
    score: float


class Retriever:
    """Retrieve relevant paper chunks using vector similarity."""

    def __init__(
        self,
        indexing_service: VectorIndexingService,
        chunk_repository: ChunkRepository,
    ):
        self.indexing_service = indexing_service
        self.chunk_repository = chunk_repository

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Retrieve relevant chunks for a natural-language query."""

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k < 1:
            raise ValueError("top_k must be positive.")

        search_results = self.indexing_service.search(
            query=query,
            top_k=top_k,
        )

        if not search_results:
            return []

        chunk_ids = [result.chunk_id for result in search_results]

        chunks = self.chunk_repository.get_by_ids(chunk_ids)

        chunks_by_id = {chunk.id: chunk for chunk in chunks}

        retrieved_chunks = []

        for result in search_results:
            chunk = chunks_by_id.get(result.chunk_id)

            if chunk is not None:
                retrieved_chunks.append(
                    RetrievedChunk(
                        chunk=chunk,
                        score=result.score,
                    )
                )

        return retrieved_chunks
