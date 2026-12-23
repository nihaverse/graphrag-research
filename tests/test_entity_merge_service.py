from uuid import uuid4

import pytest

from src.knowledge_graph import EntityMergeError, EntityMergeService
from src.storage.models import (
    Chunk,
    Entity,
    EntityAlias,
    EntityMention,
    Paper,
    Relationship,
    RelationshipEvidence,
)
from src.storage.repositories import (
    EntityAliasRepository,
    EntityMentionRepository,
    EntityRepository,
    RelationshipEvidenceRepository,
    RelationshipRepository,
)


def create_entity(name, entity_type="method"):
    return Entity(
        canonical_name=name,
        normalized_name=" ".join(name.casefold().split()),
        entity_type=entity_type,
        description=f"Description of {name}",
    )


def create_chunk(db_session):
    paper = Paper(
        title="Test Paper",
        authors=[],
        file_path="test_paper.pdf",
        file_hash=str(uuid4()),
    )
    db_session.add(paper)
    db_session.flush()

    chunk = Chunk(
        paper_id=paper.id,
        chunk_index=0,
        text="Graph neural networks are useful methods.",
        page_number=1,
        page_end=1,
        token_count=8,
        content_hash=str(uuid4()),
    )
    db_session.add(chunk)
    db_session.flush()

    return chunk


def create_service(db_session):
    return EntityMergeService(
        session=db_session,
        entity_repository=EntityRepository(db_session),
        alias_repository=EntityAliasRepository(db_session),
        mention_repository=EntityMentionRepository(db_session),
        relationship_repository=RelationshipRepository(db_session),
        evidence_repository=RelationshipEvidenceRepository(db_session),
    )


def test_successful_entity_merge(db_session):
    survivor = create_entity("Graph Neural Network")
    duplicate = create_entity("GNN")

    db_session.add_all([survivor, duplicate])
    db_session.flush()

    service = create_service(db_session)

    result = service.merge(survivor.id, duplicate.id)

    assert result.id == survivor.id
    assert EntityRepository(db_session).get_by_id(duplicate.id) is None


def test_mentions_are_transferred(db_session):
    survivor = create_entity("Graph Neural Network")
    duplicate = create_entity("GNN")
    chunk = create_chunk(db_session)

    db_session.add_all([survivor, duplicate])
    db_session.flush()

    mention = EntityMention(
        entity_id=duplicate.id,
        chunk_id=chunk.id,
        surface_form="GNN",
        start_offset=0,
        end_offset=3,
        confidence=0.95,
    )
    db_session.add(mention)
    db_session.flush()

    create_service(db_session).merge(survivor.id, duplicate.id)

    assert mention.entity_id == survivor.id


def test_aliases_are_transferred_without_duplicates(db_session):
    survivor = create_entity("Graph Neural Network")
    duplicate = create_entity("GNN")

    db_session.add_all([survivor, duplicate])
    db_session.flush()

    db_session.add_all(
        [
            EntityAlias(
                entity_id=survivor.id,
                alias="GNN",
                normalized_alias="gnn",
            ),
            EntityAlias(
                entity_id=duplicate.id,
                alias="Graph Network",
                normalized_alias="graph network",
            ),
            EntityAlias(
                entity_id=duplicate.id,
                alias="GNN",
                normalized_alias="gnn",
            ),
        ]
    )
    db_session.flush()

    create_service(db_session).merge(survivor.id, duplicate.id)

    aliases = EntityAliasRepository(db_session).get_by_entity(survivor.id)
    normalized_aliases = [alias.normalized_alias for alias in aliases]

    assert sorted(normalized_aliases) == ["gnn", "graph network"]


def test_relationship_is_redirected(db_session):
    survivor = create_entity("Graph Neural Network")
    duplicate = create_entity("GNN")
    target = create_entity("Deep Learning")

    db_session.add_all([survivor, duplicate, target])
    db_session.flush()

    relationship = Relationship(
        source_entity_id=duplicate.id,
        target_entity_id=target.id,
        relationship_type="USED_IN",
    )
    db_session.add(relationship)
    db_session.flush()

    create_service(db_session).merge(survivor.id, duplicate.id)

    assert relationship.source_entity_id == survivor.id
    assert relationship.target_entity_id == target.id


def test_duplicate_relationships_are_consolidated(db_session):
    survivor = create_entity("Graph Neural Network")
    duplicate = create_entity("GNN")
    target = create_entity("Deep Learning")

    db_session.add_all([survivor, duplicate, target])
    db_session.flush()

    existing = Relationship(
        source_entity_id=survivor.id,
        target_entity_id=target.id,
        relationship_type="USED_IN",
    )
    duplicate_relationship = Relationship(
        source_entity_id=duplicate.id,
        target_entity_id=target.id,
        relationship_type="USED_IN",
    )

    db_session.add_all([existing, duplicate_relationship])
    db_session.flush()

    create_service(db_session).merge(survivor.id, duplicate.id)

    relationships = RelationshipRepository(db_session).get_for_entity(survivor.id)

    assert len(relationships) == 1
    assert relationships[0].id == existing.id


def test_relationship_evidence_is_preserved(db_session):
    survivor = create_entity("Graph Neural Network")
    duplicate = create_entity("GNN")
    target = create_entity("Deep Learning")
    chunk = create_chunk(db_session)

    db_session.add_all([survivor, duplicate, target])
    db_session.flush()

    existing = Relationship(
        source_entity_id=survivor.id,
        target_entity_id=target.id,
        relationship_type="USED_IN",
    )
    duplicate_relationship = Relationship(
        source_entity_id=duplicate.id,
        target_entity_id=target.id,
        relationship_type="USED_IN",
    )

    db_session.add_all([existing, duplicate_relationship])
    db_session.flush()

    evidence = RelationshipEvidence(
        relationship_id=duplicate_relationship.id,
        chunk_id=chunk.id,
        evidence_text="Graph neural networks are useful methods.",
        confidence=0.95,
    )
    db_session.add(evidence)
    db_session.flush()

    create_service(db_session).merge(survivor.id, duplicate.id)

    transferred = RelationshipEvidenceRepository(db_session).get_by_relationship(
        existing.id
    )

    assert len(transferred) == 1
    assert transferred[0].evidence_text == evidence.evidence_text


def test_self_merge_is_rejected(db_session):
    entity = create_entity("Graph Neural Network")
    db_session.add(entity)
    db_session.flush()

    with pytest.raises(EntityMergeError, match="itself"):
        create_service(db_session).merge(entity.id, entity.id)


def test_different_entity_types_are_rejected(db_session):
    survivor = create_entity("Graph Neural Network", "method")
    duplicate = create_entity("Graph Neural Network", "concept")

    db_session.add_all([survivor, duplicate])
    db_session.flush()

    with pytest.raises(EntityMergeError, match="different entity types"):
        create_service(db_session).merge(survivor.id, duplicate.id)


def test_missing_survivor_is_rejected(db_session):
    duplicate = create_entity("GNN")
    db_session.add(duplicate)
    db_session.flush()

    with pytest.raises(EntityMergeError, match="Survivor entity"):
        create_service(db_session).merge(uuid4(), duplicate.id)


def test_merge_rejects_relationship_that_becomes_self_loop(db_session):
    survivor = create_entity("Graph Neural Network")
    duplicate = create_entity("GNN")

    db_session.add_all([survivor, duplicate])
    db_session.flush()

    relationship = Relationship(
        source_entity_id=duplicate.id,
        target_entity_id=survivor.id,
        relationship_type="RELATED_TO",
    )
    db_session.add(relationship)
    db_session.flush()

    survivor_id = survivor.id
    duplicate_id = duplicate.id

    service = create_service(db_session)

    with pytest.raises(EntityMergeError, match="self-relationship"):
        service.merge(survivor_id, duplicate_id)

    assert EntityRepository(db_session).get_by_id(survivor_id) is not None
    assert EntityRepository(db_session).get_by_id(duplicate_id) is not None
    assert RelationshipRepository(db_session).get_by_id(relationship.id) is not None
