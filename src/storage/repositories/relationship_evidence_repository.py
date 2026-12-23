from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from src.storage.models.relationship_evidence import RelationshipEvidence


class RelationshipEvidenceRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def create(
        self,
        evidence: RelationshipEvidence,
    ) -> RelationshipEvidence:
        self.session.add(evidence)
        self.session.flush()
        return evidence

    def get_by_id(self, evidence_id: UUID) -> RelationshipEvidence | None:
        statement = select(RelationshipEvidence).where(
            RelationshipEvidence.id == evidence_id
        )
        return self.session.scalar(statement)

    def get_by_relationship(
        self,
        relationship_id: UUID,
    ) -> list[RelationshipEvidence]:
        statement = (
            select(RelationshipEvidence)
            .where(RelationshipEvidence.relationship_id == relationship_id)
            .order_by(RelationshipEvidence.created_at)
        )
        return list(self.session.scalars(statement).all())

    def get_by_chunk(self, chunk_id: UUID) -> list[RelationshipEvidence]:
        statement = (
            select(RelationshipEvidence)
            .where(RelationshipEvidence.chunk_id == chunk_id)
            .order_by(RelationshipEvidence.created_at)
        )
        return list(self.session.scalars(statement).all())
