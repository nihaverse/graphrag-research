from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from src.storage.models.entity_mention import EntityMention


class EntityMentionRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def create(self, mention: EntityMention) -> EntityMention:
        self.session.add(mention)
        self.session.flush()
        return mention

    def get_by_id(self, mention_id: UUID) -> EntityMention | None:
        statement = select(EntityMention).where(EntityMention.id == mention_id)
        return self.session.scalar(statement)

    def get_by_entity(self, entity_id: UUID) -> list[EntityMention]:
        statement = (
            select(EntityMention)
            .where(EntityMention.entity_id == entity_id)
            .order_by(EntityMention.created_at)
        )
        return list(self.session.scalars(statement).all())

    def get_by_chunk(self, chunk_id: UUID) -> list[EntityMention]:
        statement = (
            select(EntityMention)
            .where(EntityMention.chunk_id == chunk_id)
            .order_by(EntityMention.start_offset)
        )
        return list(self.session.scalars(statement).all())
