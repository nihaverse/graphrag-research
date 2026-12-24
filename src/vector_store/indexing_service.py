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
    ):
        self.embedding_provider = embedding_provider
        self.vector_store = vector_store

        if embedding_provider.dimensions != vector_store.dimensions:
            raise ValueError("Embedding provider and FAISS dimensions must match.")

    def index_chunks(self, chunks: list) -> int:
        """Generate and persist embeddings for chunks not already indexed."""

        if not chunks:
            return 0

        missing_chunks = [
            chunk for chunk in chunks if not self.vector_store.contains_chunk(chunk.id)
        ]

        if not missing_chunks:
            return 0

        chunk_ids = [chunk.id for chunk in missing_chunks]
        texts = [chunk.text for chunk in missing_chunks]

        embeddings = self.embedding_provider.embed_documents(texts)

        self.vector_store.add_embeddings(
            chunk_ids=chunk_ids,
            embeddings=embeddings,
        )

        self.vector_store.save()

        return len(missing_chunks)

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
