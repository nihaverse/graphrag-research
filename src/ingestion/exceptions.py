class IngestionError(Exception):
    """Base exception for ingestion-related errors."""


class InvalidPDFError(IngestionError):
    """Raised when an uploaded file is not a valid PDF."""


class PDFStorageError(IngestionError):
    """Raised when PDF storage operations fail."""
