class EntityExtractionError(Exception):
    """Base exception for entity extraction failures."""


class EntityExtractionResponseError(EntityExtractionError):
    """Raised when the LLM response is invalid or cannot be parsed."""


class RelationshipExtractionError(Exception):
    """Base exception for relationship extraction errors."""


class RelationshipExtractionResponseError(RelationshipExtractionError):
    """Raised when the LLM relationship response is invalid."""
