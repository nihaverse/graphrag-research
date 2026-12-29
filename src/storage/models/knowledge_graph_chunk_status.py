import uuid
from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.storage.models.base import Base

if TYPE_CHECKING:
    from src.storage.models.chunk import Chunk


class KnowledgeGraphChunkStatus(Base):
    """Track entity and relationship extraction progress for each chunk."""

    __tablename__ = "knowledge_graph_chunk_status"

    __table_args__ = (
        CheckConstraint(
            "entity_status IN ('pending', 'completed', 'failed')",
            name="ck_kg_chunk_entity_status",
        ),
        CheckConstraint(
            "relationship_status IN ('pending', 'completed', 'failed')",
            name="ck_kg_chunk_relationship_status",
        ),
        CheckConstraint(
            "entity_attempts >= 0",
            name="ck_kg_chunk_entity_attempts_nonnegative",
        ),
        CheckConstraint(
            "relationship_attempts >= 0",
            name="ck_kg_chunk_relationship_attempts_nonnegative",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )

    chunk_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("chunks.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
        index=True,
    )

    entity_status: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        default="pending",
    )

    relationship_status: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
        default="pending",
    )

    entity_attempts: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
    )

    relationship_attempts: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
    )

    last_error: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    chunk: Mapped["Chunk"] = relationship()
