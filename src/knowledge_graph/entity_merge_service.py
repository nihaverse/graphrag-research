from uuid import UUID

from sqlalchemy.orm import Session

from src.storage.models import Entity, Relationship
from src.storage.repositories import (
    EntityAliasRepository,
    EntityMentionRepository,
    EntityRepository,
    RelationshipEvidenceRepository,
    RelationshipRepository,
)


class EntityMergeError(Exception):
    """Raised when an entity merge cannot be completed safely."""


class EntityMergeService:
    def __init__(
        self,
        session: Session,
        entity_repository: EntityRepository,
        alias_repository: EntityAliasRepository,
        mention_repository: EntityMentionRepository,
        relationship_repository: RelationshipRepository,
        evidence_repository: RelationshipEvidenceRepository,
    ) -> None:
        self.session = session
        self.entity_repository = entity_repository
        self.alias_repository = alias_repository
        self.mention_repository = mention_repository
        self.relationship_repository = relationship_repository
        self.evidence_repository = evidence_repository

    @staticmethod
    def _normalize_text(value: str) -> str:
        return " ".join(value.casefold().split())

    def _transfer_aliases(
        self,
        survivor: Entity,
        duplicate: Entity,
    ) -> None:
        survivor_aliases = {
            alias.normalized_alias
            for alias in self.alias_repository.get_by_entity(survivor.id)
        }

        duplicate_aliases = self.alias_repository.get_by_entity(duplicate.id)

        for alias in duplicate_aliases:
            if alias.normalized_alias in survivor_aliases:
                self.session.delete(alias)
            else:
                alias.entity_id = survivor.id
                survivor_aliases.add(alias.normalized_alias)

        self.session.flush()

    def _transfer_mentions(
        self,
        survivor: Entity,
        duplicate: Entity,
    ) -> None:
        mentions = self.mention_repository.get_by_entity(duplicate.id)

        for mention in mentions:
            mention.entity_id = survivor.id

        self.session.flush()

    def _transfer_relationship_evidence(
        self,
        survivor_relationship: Relationship,
        duplicate_relationship: Relationship,
    ) -> None:
        existing_evidence = self.evidence_repository.get_by_relationship(
            survivor_relationship.id
        )

        existing_keys = {
            (
                evidence.chunk_id,
                self._normalize_text(evidence.evidence_text),
            )
            for evidence in existing_evidence
        }

        duplicate_evidence = self.evidence_repository.get_by_relationship(
            duplicate_relationship.id
        )

        for evidence in duplicate_evidence:
            evidence_key = (
                evidence.chunk_id,
                self._normalize_text(evidence.evidence_text),
            )

            if evidence_key in existing_keys:
                self.session.delete(evidence)
            else:
                evidence.relationship_id = survivor_relationship.id
                existing_keys.add(evidence_key)

        self.session.flush()

    def _validate_relationship_redirects(self, survivor, duplicate):
        relationships = self.relationship_repository.get_for_entity(duplicate.id)

        for relationship in relationships:
            new_source_id = (
                survivor.id
                if relationship.source_entity_id == duplicate.id
                else relationship.source_entity_id
            )
            new_target_id = (
                survivor.id
                if relationship.target_entity_id == duplicate.id
                else relationship.target_entity_id
            )

            if new_source_id == new_target_id:
                raise EntityMergeError(
                    "Merge would create a self-relationship. "
                    "Resolve this relationship before merging."
                )

    def _redirect_relationships(
        self,
        survivor: Entity,
        duplicate: Entity,
    ) -> None:
        relationships = self.relationship_repository.get_for_entity(duplicate.id)

        for relationship in relationships:
            new_source_id = (
                survivor.id
                if relationship.source_entity_id == duplicate.id
                else relationship.source_entity_id
            )
            new_target_id = (
                survivor.id
                if relationship.target_entity_id == duplicate.id
                else relationship.target_entity_id
            )

            # Refuse the merge rather than silently discard evidence
            # belonging to a relationship that would become a self-loop.
            if new_source_id == new_target_id:
                raise EntityMergeError(
                    "Merge would create a self-relationship. "
                    "Resolve this relationship before merging."
                )

            existing_relationship = self.relationship_repository.get_by_triple(
                new_source_id,
                relationship.relationship_type,
                new_target_id,
            )

            if existing_relationship is not None:
                self._transfer_relationship_evidence(
                    existing_relationship,
                    relationship,
                )
                self.session.delete(relationship)
            else:
                relationship.source_entity_id = new_source_id
                relationship.target_entity_id = new_target_id

            self.session.flush()

    def merge(
        self,
        survivor_id: UUID,
        duplicate_id: UUID,
    ) -> Entity:
        if survivor_id == duplicate_id:
            raise EntityMergeError("Cannot merge an entity with itself.")

        survivor = self.entity_repository.get_by_id(survivor_id)
        duplicate = self.entity_repository.get_by_id(duplicate_id)

        if survivor is None:
            raise EntityMergeError("Survivor entity does not exist.")

        if duplicate is None:
            raise EntityMergeError("Duplicate entity does not exist.")

        if survivor.entity_type != duplicate.entity_type:
            raise EntityMergeError("Cannot merge entities with different entity types.")

        self._validate_relationship_redirects(survivor, duplicate)

        self._transfer_mentions(survivor, duplicate)
        self._transfer_aliases(survivor, duplicate)
        self._redirect_relationships(survivor, duplicate)

        self.session.delete(duplicate)
        self.session.flush()

        return survivor
