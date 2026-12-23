class EntityExtractionError(Exception):
    """Base exception for entity extraction failures."""


class EntityExtractionResponseError(EntityExtractionError):
    """Raised when the LLM response is invalid or cannot be parsed."""
