class RAGError(Exception):
    """Base exception for RAG operations."""


class RetrievalError(RAGError):
    """Error during document retrieval."""


class ContextBuildingError(RAGError):
    """Error while constructing retrieval context."""


class CitationValidationError(RAGError):
    """Invalid or unknown source citation in a generated answer."""
