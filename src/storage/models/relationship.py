import uuid
from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import (
    JSON,
    CheckConstraint,
    DateTime,
    ForeignKey,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.storage.models.base import Base

if TYPE_CHECKING:
    from src.storage.models.entity import Entity
    from src.storage.models.relationship_evidence import RelationshipEvidence


class Relationship(Base):
    __tablename__ = "relationships"

    __table_args__ = (
        UniqueConstraint(
            "source_entity_id",
            "relationship_type",
            "target_entity_id",
            name="uq_relationships_directed_triple",
        ),
        CheckConstraint(
            "source_entity_id != target_entity_id",
            name="different_source_target",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )

    source_entity_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("entities.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    target_entity_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("entities.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    relationship_type: Mapped[str] = mapped_column(
        String(200),
        nullable=False,
    )

    description: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    properties_json: Mapped[dict] = mapped_column(
        "properties",
        JSON,
        nullable=False,
        default=dict,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    source_entity: Mapped["Entity"] = relationship(
        back_populates="outgoing_relationships",
        foreign_keys=[source_entity_id],
    )

    target_entity: Mapped["Entity"] = relationship(
        back_populates="incoming_relationships",
        foreign_keys=[target_entity_id],
    )

    evidence: Mapped[list["RelationshipEvidence"]] = relationship(
        back_populates="relationship",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
