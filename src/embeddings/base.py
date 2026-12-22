from abc import ABC, abstractmethod


class EmbeddingProvider(ABC):
    """Abstract interface for text embedding providers."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return the embedding model identifier."""

    @property
    @abstractmethod
    def dimensions(self) -> int:
        """Return the expected embedding vector dimension."""

    @abstractmethod
    def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        """Generate embeddings for document chunks."""

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        """Generate an embedding for a search query."""
