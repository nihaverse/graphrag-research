import uuid
from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import (
    JSON,
    DateTime,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.storage.models.base import Base

if TYPE_CHECKING:
    from src.storage.models.entity_alias import EntityAlias
    from src.storage.models.entity_mention import EntityMention
    from src.storage.models.relationship import Relationship


class Entity(Base):
    __tablename__ = "entities"

    __table_args__ = (
        UniqueConstraint(
            "normalized_name",
            "entity_type",
            name="uq_entities_normalized_name_type",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )

    canonical_name: Mapped[str] = mapped_column(
        String(500),
        nullable=False,
    )

    normalized_name: Mapped[str] = mapped_column(
        String(500),
        nullable=False,
        index=True,
    )

    entity_type: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
        index=True,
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

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    mentions: Mapped[list["EntityMention"]] = relationship(
        back_populates="entity",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    aliases: Mapped[list["EntityAlias"]] = relationship(
        back_populates="entity",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    outgoing_relationships: Mapped[list["Relationship"]] = relationship(
        back_populates="source_entity",
        foreign_keys="Relationship.source_entity_id",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )

    incoming_relationships: Mapped[list["Relationship"]] = relationship(
        back_populates="target_entity",
        foreign_keys="Relationship.target_entity_id",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
