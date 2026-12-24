from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from src.storage.models.entity_alias import EntityAlias


class EntityAliasRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def create(self, alias: EntityAlias) -> EntityAlias:
        self.session.add(alias)
        self.session.flush()
        return alias

    def get_by_id(self, alias_id: UUID) -> EntityAlias | None:
        statement = select(EntityAlias).where(EntityAlias.id == alias_id)
        return self.session.scalar(statement)

    def get_by_normalized_alias(
        self,
        normalized_alias: str,
    ) -> list[EntityAlias]:
        statement = (
            select(EntityAlias)
            .where(EntityAlias.normalized_alias == normalized_alias)
            .order_by(EntityAlias.created_at)
        )
        return list(self.session.scalars(statement).all())

    def get_by_entity(self, entity_id: UUID) -> list[EntityAlias]:
        statement = (
            select(EntityAlias)
            .where(EntityAlias.entity_id == entity_id)
            .order_by(EntityAlias.created_at)
        )
        return list(self.session.scalars(statement).all())

    def get_by_entity_and_normalized_alias(
        self,
        entity_id: UUID,
        normalized_alias: str,
    ) -> EntityAlias | None:
        statement = select(EntityAlias).where(
            EntityAlias.entity_id == entity_id,
            EntityAlias.normalized_alias == normalized_alias,
        )
        return self.session.scalar(statement)

    def get_all(self) -> list[EntityAlias]:
        statement = select(EntityAlias).order_by(EntityAlias.alias)
        return list(self.session.scalars(statement).all())
