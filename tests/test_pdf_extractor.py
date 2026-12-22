import pymupdf
import pytest

from src.ingestion.exceptions import InvalidPDFError
from src.ingestion.pdf_extractor import PDFExtractor


@pytest.fixture
def sample_pdf(tmp_path):
    pdf_path = tmp_path / "sample.pdf"

    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "GraphRAG research paper sample text.")

    document.set_metadata(
        {
            "title": "GraphRAG Sample Paper",
            "author": "Alice; Bob",
            "subject": "Research paper abstract",
        }
    )

    document.save(pdf_path)
    document.close()

    return pdf_path


def test_extract_pdf_metadata_and_pages(sample_pdf):
    extractor = PDFExtractor()

    result = extractor.extract(sample_pdf)

    assert result.metadata.title == "GraphRAG Sample Paper"
    assert result.metadata.authors == ["Alice", "Bob"]
    assert result.metadata.page_count == 1
    assert len(result.pages) == 1
    assert result.pages[0].page_number == 1
    assert "GraphRAG research paper sample text" in result.pages[0].text


def test_reject_invalid_pdf(tmp_path):
    invalid_pdf = tmp_path / "invalid.pdf"
    invalid_pdf.write_text("Not a real PDF")

    extractor = PDFExtractor()

    with pytest.raises(InvalidPDFError):
        extractor.extract(invalid_pdf)
