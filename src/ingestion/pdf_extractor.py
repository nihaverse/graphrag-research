import logging
from pathlib import Path

import pymupdf
from pydantic import BaseModel, Field

from src.ingestion.exceptions import InvalidPDFError

logger = logging.getLogger(__name__)


class PDFMetadata(BaseModel):
    """Metadata extracted from a PDF."""

    title: str | None = None
    authors: list[str] = Field(default_factory=list)
    subject: str | None = None
    keywords: list[str] = Field(default_factory=list)
    page_count: int
    creator: str | None = None
    producer: str | None = None


class ExtractedPage(BaseModel):
    """Text extracted from one PDF page."""

    page_number: int
    text: str


class PDFExtractionResult(BaseModel):
    """Complete PDF extraction result."""

    metadata: PDFMetadata
    pages: list[ExtractedPage]


class PDFExtractor:
    """Extract metadata and page-wise text from research papers."""

    @staticmethod
    def extract(pdf_path: Path) -> PDFExtractionResult:
        pdf_path = Path(pdf_path)

        if not pdf_path.is_file() or pdf_path.suffix.lower() != ".pdf":
            raise InvalidPDFError("A valid PDF file path is required.")

        try:
            with pymupdf.open(pdf_path) as document:
                if document.is_encrypted:
                    raise InvalidPDFError("Encrypted PDFs are not supported.")

                raw_metadata = document.metadata or {}

                title = raw_metadata.get("title") or None
                author = raw_metadata.get("author") or None

                metadata = PDFMetadata(
                    title=title,
                    authors=[item.strip() for item in author.split(";") if item.strip()]
                    if author
                    else [],
                    subject=raw_metadata.get("subject") or None,
                    keywords=[
                        item.strip()
                        for item in (raw_metadata.get("keywords") or "").split(",")
                        if item.strip()
                    ],
                    page_count=len(document),
                    creator=raw_metadata.get("creator") or None,
                    producer=raw_metadata.get("producer") or None,
                )

                pages = [
                    ExtractedPage(
                        page_number=page_number,
                        text=page.get_text("text"),
                    )
                    for page_number, page in enumerate(document, start=1)
                ]

                logger.info(
                    "Extracted %d pages from %s",
                    metadata.page_count,
                    pdf_path.name,
                )

                return PDFExtractionResult(
                    metadata=metadata,
                    pages=pages,
                )

        except InvalidPDFError:
            raise
        except (pymupdf.FileDataError, RuntimeError, OSError) as exc:
            raise InvalidPDFError(
                f"Unable to extract content from PDF: {pdf_path.name}"
            ) from exc
