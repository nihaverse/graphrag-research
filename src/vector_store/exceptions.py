class VectorStoreError(Exception):
    """Base exception for vector store operations."""


class VectorStoreConfigurationError(VectorStoreError):
    """Invalid vector store configuration."""


class VectorStoreDimensionError(VectorStoreError):
    """Embedding dimensions do not match the index."""


class VectorStorePersistenceError(VectorStoreError):
    """Failed to save or load the vector store."""
