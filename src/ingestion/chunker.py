import hashlib

from pydantic import BaseModel, Field

from src.ingestion.pdf_extractor import ExtractedPage
from src.ingestion.text_cleaner import TextCleaner


class TextChunk(BaseModel):
    """A text chunk with source-page information."""

    chunk_index: int
    text: str
    page_number: int
    page_end: int
    token_count: int = Field(ge=0)
    content_hash: str


class TextChunker:
    """Split extracted pages into overlapping, page-aware chunks."""

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 100,
    ):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive.")

        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError(
                "chunk_overlap must be non-negative and smaller than chunk_size."
            )

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.step_size = chunk_size - chunk_overlap

    def chunk_pages(self, pages: list[ExtractedPage]) -> list[TextChunk]:
        chunks: list[TextChunk] = []

        for page in pages:
            cleaned_text = TextCleaner.clean(page.text)

            if not cleaned_text:
                continue

            words = cleaned_text.split()

            for start in range(0, len(words), self.step_size):
                end = min(start + self.chunk_size, len(words))
                chunk_text = " ".join(words[start:end])

                if not chunk_text:
                    continue

                content_hash = hashlib.sha256(chunk_text.encode("utf-8")).hexdigest()

                chunks.append(
                    TextChunk(
                        chunk_index=len(chunks),
                        text=chunk_text,
                        page_number=page.page_number,
                        page_end=page.page_number,
                        token_count=len(words[start:end]),
                        content_hash=content_hash,
                    )
                )

                if end == len(words):
                    break

        return chunks
