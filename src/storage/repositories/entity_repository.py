from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from src.storage.models.entity import Entity


class EntityRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def create(self, entity: Entity) -> Entity:
        self.session.add(entity)
        self.session.flush()
        return entity

    def get_by_id(self, entity_id: UUID) -> Entity | None:
        statement = select(Entity).where(Entity.id == entity_id)
        return self.session.scalar(statement)

    def get_by_normalized_name(
        self,
        normalized_name: str,
        entity_type: str,
    ) -> Entity | None:
        statement = select(Entity).where(
            Entity.normalized_name == normalized_name,
            Entity.entity_type == entity_type,
        )
        return self.session.scalar(statement)

    def get_by_type(
        self,
        entity_type: str,
        limit: int = 100,
        offset: int = 0,
    ) -> list[Entity]:
        statement = (
            select(Entity)
            .where(Entity.entity_type == entity_type)
            .order_by(Entity.canonical_name)
            .limit(limit)
            .offset(offset)
        )
        return list(self.session.scalars(statement).all())

    def get_all(self):
        statement = select(Entity).order_by(Entity.canonical_name)
        return list(self.session.scalars(statement).all())
