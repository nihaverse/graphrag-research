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
        """Generate and persist embeddings for supplied chunks."""

        if not chunks:
            return 0

        chunk_ids = [chunk.id for chunk in chunks]
        texts = [chunk.text for chunk in chunks]

        embeddings = self.embedding_provider.embed_documents(texts)

        self.vector_store.add_embeddings(
            chunk_ids=chunk_ids,
            embeddings=embeddings,
        )

        self.vector_store.save()

        return len(chunks)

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
