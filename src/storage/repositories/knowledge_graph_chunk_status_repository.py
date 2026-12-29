from typing import ClassVar
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from src.storage.models.chunk import Chunk
from src.storage.models.knowledge_graph_chunk_status import (
    KnowledgeGraphChunkStatus,
)


class KnowledgeGraphChunkStatusRepository:
    """Manage per-chunk knowledge graph extraction progress."""

    VALID_STATUSES: ClassVar[set[str]] = {"pending", "completed", "failed"}

    def __init__(self, session: Session) -> None:
        self.session = session

    def create(
        self,
        status: KnowledgeGraphChunkStatus,
    ) -> KnowledgeGraphChunkStatus:
        self.session.add(status)
        self.session.flush()
        return status

    def get_by_chunk_id(
        self,
        chunk_id: UUID,
    ) -> KnowledgeGraphChunkStatus | None:
        statement = select(KnowledgeGraphChunkStatus).where(
            KnowledgeGraphChunkStatus.chunk_id == chunk_id
        )
        return self.session.scalar(statement)

    def get_or_create(
        self,
        chunk_id: UUID,
    ) -> KnowledgeGraphChunkStatus:
        status = self.get_by_chunk_id(chunk_id)

        if status is not None:
            return status

        status = KnowledgeGraphChunkStatus(chunk_id=chunk_id)
        return self.create(status)

    def get_for_paper(
        self,
        paper_id: UUID,
    ) -> list[KnowledgeGraphChunkStatus]:
        statement = (
            select(KnowledgeGraphChunkStatus)
            .join(
                Chunk,
                KnowledgeGraphChunkStatus.chunk_id == Chunk.id,
            )
            .where(Chunk.paper_id == paper_id)
            .order_by(Chunk.chunk_index)
        )
        return list(self.session.scalars(statement).all())

    def update_entity_status(
        self,
        status: KnowledgeGraphChunkStatus,
        new_status: str,
        error: str | None = None,
    ) -> KnowledgeGraphChunkStatus:
        self._update_stage(
            status=status,
            stage="entity",
            new_status=new_status,
            error=error,
        )
        return status

    def update_relationship_status(
        self,
        status: KnowledgeGraphChunkStatus,
        new_status: str,
        error: str | None = None,
    ) -> KnowledgeGraphChunkStatus:
        self._update_stage(
            status=status,
            stage="relationship",
            new_status=new_status,
            error=error,
        )
        return status

    def _update_stage(
        self,
        status: KnowledgeGraphChunkStatus,
        stage: str,
        new_status: str,
        error: str | None,
    ) -> None:
        if new_status not in self.VALID_STATUSES:
            raise ValueError(f"Invalid extraction status: {new_status}")

        if stage not in {"entity", "relationship"}:
            raise ValueError(f"Invalid extraction stage: {stage}")

        setattr(status, f"{stage}_status", new_status)

        status.last_error = error
        self.session.flush()

    def begin_entity_attempt(
        self,
        status: KnowledgeGraphChunkStatus,
    ) -> KnowledgeGraphChunkStatus:
        status.entity_status = "pending"
        status.entity_attempts += 1
        status.last_error = None
        self.session.flush()
        return status

    def begin_relationship_attempt(
        self,
        status: KnowledgeGraphChunkStatus,
    ) -> KnowledgeGraphChunkStatus:
        status.relationship_status = "pending"
        status.relationship_attempts += 1
        status.last_error = None
        self.session.flush()
        return status
