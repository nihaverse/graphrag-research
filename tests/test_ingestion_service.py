import pymupdf

from src.ingestion.ingestion_service import IngestionService
from src.ingestion.pdf_storage import PDFStorageService
from src.storage.repositories import ChunkRepository, PaperRepository


def create_sample_pdf(path):
    document = pymupdf.open()

    page = document.new_page()
    page.insert_text(
        (72, 72),
        "GraphRAG combines knowledge graphs with retrieval augmented generation. " * 40,
    )

    document.set_metadata(
        {
            "title": "GraphRAG Integration Test",
            "author": "Test Author",
            "subject": "Testing research paper ingestion",
        }
    )

    document.save(path)
    document.close()


def test_successful_pdf_ingestion(db_session, tmp_path):
    source_pdf = tmp_path / "research.pdf"
    create_sample_pdf(source_pdf)

    storage = PDFStorageService(
        storage_dir=tmp_path / "stored_pdfs",
    )

    service = IngestionService(
        session=db_session,
        storage_service=storage,
    )

    paper = service.ingest_pdf(source_pdf)

    paper_repository = PaperRepository(db_session)
    chunk_repository = ChunkRepository(db_session)

    saved_paper = paper_repository.get_by_id(paper.id)
    saved_chunks = chunk_repository.get_by_paper(paper.id)

    assert saved_paper is not None
    assert saved_paper.title == "GraphRAG Integration Test"
    assert saved_paper.file_hash is not None
    assert len(saved_chunks) > 0
    assert all(chunk.paper_id == paper.id for chunk in saved_chunks)


def test_duplicate_ingestion_does_not_create_duplicate_paper(
    db_session,
    tmp_path,
):
    source_pdf = tmp_path / "research.pdf"
    create_sample_pdf(source_pdf)

    storage = PDFStorageService(
        storage_dir=tmp_path / "stored_pdfs",
    )

    service = IngestionService(
        session=db_session,
        storage_service=storage,
    )

    first_paper = service.ingest_pdf(source_pdf)
    second_paper = service.ingest_pdf(source_pdf)

    papers = PaperRepository(db_session).get_all()

    assert first_paper.id == second_paper.id
    assert len(papers) == 1
