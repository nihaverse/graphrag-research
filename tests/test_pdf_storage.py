import pytest

from src.ingestion.exceptions import InvalidPDFError
from src.ingestion.pdf_storage import PDFStorageService


def test_store_valid_pdf(tmp_path):
    source = tmp_path / "sample.pdf"
    source.write_bytes(b"%PDF-1.4\nsample content")

    storage = PDFStorageService(storage_dir=tmp_path / "storage")

    stored_path, file_hash = storage.store_pdf(source)

    assert stored_path.exists()
    assert stored_path.suffix == ".pdf"
    assert len(file_hash) == 64


def test_duplicate_pdf_uses_existing_file(tmp_path):
    source = tmp_path / "sample.pdf"
    source.write_bytes(b"%PDF-1.4\nsample content")

    storage = PDFStorageService(storage_dir=tmp_path / "storage")

    first_path, first_hash = storage.store_pdf(source)
    second_path, second_hash = storage.store_pdf(source)

    assert first_path == second_path
    assert first_hash == second_hash


def test_reject_non_pdf_file(tmp_path):
    source = tmp_path / "sample.txt"
    source.write_text("This is not a PDF")

    storage = PDFStorageService(storage_dir=tmp_path / "storage")

    with pytest.raises(InvalidPDFError):
        storage.store_pdf(source)
