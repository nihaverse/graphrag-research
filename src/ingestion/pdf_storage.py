import hashlib
import logging
from pathlib import Path
from uuid import uuid4

from src.config import get_settings
from src.ingestion.exceptions import InvalidPDFError, PDFStorageError

logger = logging.getLogger(__name__)

PDF_SIGNATURE = b"%PDF-"


class PDFStorageService:
    """Validate and store research paper PDFs locally."""

    def __init__(self, storage_dir: Path | None = None):
        self.storage_dir = storage_dir or get_settings().pdf_storage_dir
        self.storage_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def validate_pdf(file_path: Path) -> None:
        """Validate PDF extension and file signature."""

        if file_path.suffix.lower() != ".pdf":
            raise InvalidPDFError("Only PDF files are accepted.")

        if not file_path.is_file():
            raise InvalidPDFError("The provided file does not exist.")

        try:
            with file_path.open("rb") as file:
                signature = file.read(1024)

            if PDF_SIGNATURE not in signature:
                raise InvalidPDFError("The file does not have a valid PDF signature.")

        except OSError as exc:
            raise PDFStorageError("Unable to read the uploaded file.") from exc

    @staticmethod
    def calculate_hash(file_path: Path) -> str:
        """Calculate SHA-256 hash without loading the entire file into memory."""

        sha256 = hashlib.sha256()

        try:
            with file_path.open("rb") as file:
                for block in iter(lambda: file.read(1024 * 1024), b""):
                    sha256.update(block)

            return sha256.hexdigest()

        except OSError as exc:
            raise PDFStorageError("Unable to calculate PDF hash.") from exc

    def store_pdf(self, source_path: Path) -> tuple[Path, str]:
        """
        Validate and store a PDF.

        Returns:
            Tuple containing stored file path and SHA-256 hash.
        """

        source_path = Path(source_path)
        self.validate_pdf(source_path)

        file_hash = self.calculate_hash(source_path)
        destination = self.storage_dir / f"{file_hash}.pdf"

        if destination.exists():
            logger.info("Duplicate PDF detected: %s", file_hash)
            return destination, file_hash

        temporary_path = self.storage_dir / f".{uuid4().hex}.tmp"

        try:
            with (
                source_path.open("rb") as source,
                temporary_path.open("xb") as destination_file,
            ):
                while block := source.read(1024 * 1024):
                    destination_file.write(block)

            temporary_path.replace(destination)

            logger.info("PDF stored successfully: %s", file_hash)

            return destination, file_hash

        except OSError as exc:
            raise PDFStorageError("Unable to store PDF.") from exc

        finally:
            temporary_path.unlink(missing_ok=True)
