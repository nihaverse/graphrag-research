import uuid

from sqlalchemy import delete, select
from sqlalchemy.orm import Session, selectinload

from src.storage.models.chunk import Chunk


class ChunkRepository:
    """Database operations for paper chunks."""

    def __init__(self, session: Session):
        self.session = session

    def create(self, chunk: Chunk) -> Chunk:
        """Insert a single chunk."""
        self.session.add(chunk)
        self.session.flush()
        return chunk

    def create_many(self, chunks: list[Chunk]) -> list[Chunk]:
        """Insert multiple chunks efficiently."""
        if not chunks:
            return []

        self.session.add_all(chunks)
        self.session.flush()
        return chunks

    def get_by_id(self, chunk_id: uuid.UUID) -> Chunk | None:
        """Retrieve a chunk by UUID."""
        return self.session.get(Chunk, chunk_id)

    def get_by_paper(
        self,
        paper_id: uuid.UUID,
    ) -> list[Chunk]:
        """Retrieve all chunks belonging to a paper."""
        statement = (
            select(Chunk)
            .where(Chunk.paper_id == paper_id)
            .order_by(Chunk.chunk_index.asc())
        )

        return list(self.session.scalars(statement).all())

    def get_by_paper_and_index(
        self,
        paper_id: uuid.UUID,
        chunk_index: int,
    ) -> Chunk | None:
        """Retrieve a particular chunk of a paper."""
        statement = select(Chunk).where(
            Chunk.paper_id == paper_id,
            Chunk.chunk_index == chunk_index,
        )

        return self.session.scalar(statement)

    def delete_by_paper(self, paper_id: uuid.UUID) -> int:
        """Delete all chunks belonging to a paper."""
        statement = delete(Chunk).where(Chunk.paper_id == paper_id)

        result = self.session.execute(statement)
        self.session.flush()

        return result.rowcount or 0
    
    def get_by_ids(self, chunk_ids: list[uuid.UUID]) -> list[Chunk]:
        """Retrieve chunks and their papers using a list of UUIDs."""

        if not chunk_ids:
            return []

        statement = (
            select(Chunk)
            .options(selectinload(Chunk.paper))
            .where(Chunk.id.in_(chunk_ids))
        )

        return list(self.session.scalars(statement).all())

