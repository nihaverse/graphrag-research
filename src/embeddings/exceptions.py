class EmbeddingError(Exception):
    """Base exception for embedding operations."""


class EmbeddingConfigurationError(EmbeddingError):
    """Raised when embedding configuration is invalid."""


class EmbeddingProviderError(EmbeddingError):
    """Raised when an embedding provider request fails."""


class EmbeddingDimensionError(EmbeddingError):
    """Raised when an embedding has an unexpected dimension."""
