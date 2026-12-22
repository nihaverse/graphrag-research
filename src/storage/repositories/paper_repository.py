import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from src.storage.models.paper import Paper


class PaperRepository:
    """Database operations for research papers."""

    def __init__(self, session: Session):
        self.session = session

    def create(self, paper: Paper) -> Paper:
        """Insert a new paper."""
        self.session.add(paper)
        self.session.flush()
        return paper

    def get_by_id(self, paper_id: uuid.UUID) -> Paper | None:
        """Retrieve a paper using its UUID."""
        return self.session.get(Paper, paper_id)

    def get_by_file_hash(self, file_hash: str) -> Paper | None:
        """Find a paper using its PDF SHA-256 hash."""
        statement = select(Paper).where(Paper.file_hash == file_hash)
        return self.session.scalar(statement)

    def get_all(self, limit: int = 100, offset: int = 0) -> list[Paper]:
        """Retrieve papers with pagination."""
        statement = (
            select(Paper).order_by(Paper.created_at.desc()).limit(limit).offset(offset)
        )
        return list(self.session.scalars(statement).all())

    def delete(self, paper_id: uuid.UUID) -> bool:
        """Delete a paper and its associated chunks."""
        paper = self.get_by_id(paper_id)

        if paper is None:
            return False

        self.session.delete(paper)
        self.session.flush()
        return True
