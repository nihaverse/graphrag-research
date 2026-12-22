import logging
import uuid
from pathlib import Path

from sqlalchemy.orm import Session

from src.ingestion.chunker import TextChunker
from src.ingestion.pdf_extractor import PDFExtractor
from src.ingestion.pdf_storage import PDFStorageService
from src.storage.models import Chunk, Paper
from src.storage.repositories import ChunkRepository, PaperRepository

logger = logging.getLogger(__name__)


class IngestionService:
    """Orchestrate PDF ingestion and database persistence."""

    def __init__(
        self,
        session: Session,
        storage_service: PDFStorageService | None = None,
        extractor: PDFExtractor | None = None,
        chunker: TextChunker | None = None,
    ):
        self.session = session
        self.storage = storage_service or PDFStorageService()
        self.extractor = extractor or PDFExtractor()
        self.chunker = chunker or TextChunker()

        self.paper_repository = PaperRepository(session)
        self.chunk_repository = ChunkRepository(session)

    def ingest_pdf(self, source_path: Path) -> Paper:
        """Store, extract, chunk and persist a research paper."""

        stored_path, file_hash = self.storage.store_pdf(source_path)

        existing_paper = self.paper_repository.get_by_file_hash(file_hash)

        if existing_paper is not None:
            logger.info("Paper already ingested: %s", file_hash)
            return existing_paper

        extraction = self.extractor.extract(stored_path)

        chunks = self.chunker.chunk_pages(extraction.pages)

        paper_id = uuid.uuid5(uuid.NAMESPACE_URL, file_hash)

        title = extraction.metadata.title or Path(source_path).stem

        paper = Paper(
            id=paper_id,
            title=title,
            authors=extraction.metadata.authors,
            abstract=extraction.metadata.subject,
            file_path=str(stored_path),
            file_hash=file_hash,
            page_count=extraction.metadata.page_count,
            metadata_json={
                "keywords": extraction.metadata.keywords,
                "creator": extraction.metadata.creator,
                "producer": extraction.metadata.producer,
            },
            publication_year=None,
        )

        database_chunks = [
            Chunk(
                id=uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    f"{paper_id}:{chunk.chunk_index}",
                ),
                paper_id=paper_id,
                chunk_index=chunk.chunk_index,
                text=chunk.text,
                page_number=chunk.page_number,
                page_end=chunk.page_end,
                token_count=chunk.token_count,
                content_hash=chunk.content_hash,
            )
            for chunk in chunks
        ]

        try:
            self.paper_repository.create(paper)
            self.chunk_repository.create_many(database_chunks)

            self.session.commit()

            logger.info(
                "Paper ingestion completed: %s (%d chunks)",
                paper.title,
                len(database_chunks),
            )

            return paper

        except Exception:
            self.session.rollback()
            logger.exception("Paper ingestion failed.")
            raise
