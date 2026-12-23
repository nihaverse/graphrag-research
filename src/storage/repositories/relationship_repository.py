from uuid import UUID

from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from src.storage.models.relationship import Relationship


class RelationshipRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def create(self, relationship: Relationship) -> Relationship:
        self.session.add(relationship)
        self.session.flush()
        return relationship

    def get_by_id(self, relationship_id: UUID) -> Relationship | None:
        statement = select(Relationship).where(Relationship.id == relationship_id)
        return self.session.scalar(statement)

    def get_by_triple(
        self,
        source_entity_id: UUID,
        relationship_type: str,
        target_entity_id: UUID,
    ) -> Relationship | None:
        statement = select(Relationship).where(
            Relationship.source_entity_id == source_entity_id,
            Relationship.relationship_type == relationship_type,
            Relationship.target_entity_id == target_entity_id,
        )
        return self.session.scalar(statement)

    def get_for_entity(self, entity_id: UUID) -> list[Relationship]:
        statement = (
            select(Relationship)
            .where(
                or_(
                    Relationship.source_entity_id == entity_id,
                    Relationship.target_entity_id == entity_id,
                )
            )
            .order_by(Relationship.created_at)
        )
        return list(self.session.scalars(statement).all())

    def get_outgoing(self, entity_id: UUID) -> list[Relationship]:
        statement = (
            select(Relationship)
            .where(Relationship.source_entity_id == entity_id)
            .order_by(Relationship.created_at)
        )
        return list(self.session.scalars(statement).all())

    def get_incoming(self, entity_id: UUID) -> list[Relationship]:
        statement = (
            select(Relationship)
            .where(Relationship.target_entity_id == entity_id)
            .order_by(Relationship.created_at)
        )
        return list(self.session.scalars(statement).all())

    def get_all(self):
        statement = select(Relationship).order_by(Relationship.created_at)
        return list(self.session.scalars(statement).all())
