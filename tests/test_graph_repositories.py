import uuid

from src.storage.models import (
    Chunk,
    Entity,
    EntityMention,
    Paper,
    Relationship,
    RelationshipEvidence,
)
from src.storage.repositories import (
    EntityMentionRepository,
    EntityRepository,
    RelationshipEvidenceRepository,
    RelationshipRepository,
)


def create_test_chunk(db_session):
    paper = Paper(
        title="Graph Research Paper",
        authors=["Author One"],
        abstract="Test abstract",
        publication_year=2025,
        file_path="data/papers/graph_test.pdf",
        file_hash=uuid.uuid4().hex,
        page_count=5,
    )
    db_session.add(paper)
    db_session.flush()

    chunk = Chunk(
        paper_id=paper.id,
        chunk_index=0,
        text="Graph neural networks improve information retrieval.",
        page_number=1,
        page_end=1,
        token_count=8,
    )
    db_session.add(chunk)
    db_session.flush()

    return chunk


def create_test_entity(
    canonical_name="Graph Neural Network",
    normalized_name="graph neural network",
    entity_type="method",
):
    return Entity(
        canonical_name=canonical_name,
        normalized_name=normalized_name,
        entity_type=entity_type,
        description="A graph-based neural network method.",
    )


def test_create_and_get_entity(db_session):
    repository = EntityRepository(db_session)
    entity = repository.create(create_test_entity())

    result = repository.get_by_id(entity.id)

    assert result is not None
    assert result.canonical_name == "Graph Neural Network"


def test_get_entity_by_normalized_name(db_session):
    repository = EntityRepository(db_session)
    entity = repository.create(create_test_entity())

    result = repository.get_by_normalized_name(
        "graph neural network",
        "method",
    )

    assert result is not None
    assert result.id == entity.id


def test_get_entities_by_type(db_session):
    repository = EntityRepository(db_session)

    repository.create(create_test_entity())
    repository.create(
        create_test_entity(
            canonical_name="Knowledge Graph",
            normalized_name="knowledge graph",
            entity_type="concept",
        )
    )

    result = repository.get_by_type("method")

    assert len(result) == 1
    assert result[0].canonical_name == "Graph Neural Network"


def test_create_and_get_relationship(db_session):
    entity_repository = EntityRepository(db_session)
    relationship_repository = RelationshipRepository(db_session)

    source = entity_repository.create(create_test_entity())
    target = entity_repository.create(
        create_test_entity(
            canonical_name="Information Retrieval",
            normalized_name="information retrieval",
            entity_type="task",
        )
    )

    relationship = relationship_repository.create(
        Relationship(
            source_entity_id=source.id,
            target_entity_id=target.id,
            relationship_type="IMPROVES",
            description="The method improves the task.",
        )
    )

    result = relationship_repository.get_by_id(relationship.id)

    assert result is not None
    assert result.source_entity_id == source.id
    assert result.target_entity_id == target.id


def test_get_relationship_by_triple(db_session):
    entity_repository = EntityRepository(db_session)
    relationship_repository = RelationshipRepository(db_session)

    source = entity_repository.create(create_test_entity())
    target = entity_repository.create(
        create_test_entity(
            canonical_name="Information Retrieval",
            normalized_name="information retrieval",
            entity_type="task",
        )
    )

    relationship = relationship_repository.create(
        Relationship(
            source_entity_id=source.id,
            target_entity_id=target.id,
            relationship_type="IMPROVES",
        )
    )

    result = relationship_repository.get_by_triple(
        source.id,
        "IMPROVES",
        target.id,
    )

    assert result is not None
    assert result.id == relationship.id


def test_get_incoming_and_outgoing_relationships(db_session):
    entity_repository = EntityRepository(db_session)
    relationship_repository = RelationshipRepository(db_session)

    source = entity_repository.create(create_test_entity())
    target = entity_repository.create(
        create_test_entity(
            canonical_name="Information Retrieval",
            normalized_name="information retrieval",
            entity_type="task",
        )
    )

    relationship = relationship_repository.create(
        Relationship(
            source_entity_id=source.id,
            target_entity_id=target.id,
            relationship_type="IMPROVES",
        )
    )

    outgoing = relationship_repository.get_outgoing(source.id)
    incoming = relationship_repository.get_incoming(target.id)
    all_relationships = relationship_repository.get_for_entity(source.id)

    assert len(outgoing) == 1
    assert outgoing[0].id == relationship.id
    assert len(incoming) == 1
    assert incoming[0].id == relationship.id
    assert len(all_relationships) == 1


def test_entity_mentions_by_entity_and_chunk(db_session):
    chunk = create_test_chunk(db_session)
    entity_repository = EntityRepository(db_session)
    mention_repository = EntityMentionRepository(db_session)

    entity = entity_repository.create(create_test_entity())

    mention = mention_repository.create(
        EntityMention(
            entity_id=entity.id,
            chunk_id=chunk.id,
            surface_form="graph neural networks",
            start_offset=0,
            end_offset=22,
            confidence=0.95,
        )
    )

    by_entity = mention_repository.get_by_entity(entity.id)
    by_chunk = mention_repository.get_by_chunk(chunk.id)

    assert len(by_entity) == 1
    assert by_entity[0].id == mention.id
    assert len(by_chunk) == 1
    assert by_chunk[0].id == mention.id


def test_relationship_evidence_by_relationship_and_chunk(db_session):
    chunk = create_test_chunk(db_session)
    entity_repository = EntityRepository(db_session)
    relationship_repository = RelationshipRepository(db_session)
    evidence_repository = RelationshipEvidenceRepository(db_session)

    source = entity_repository.create(create_test_entity())
    target = entity_repository.create(
        create_test_entity(
            canonical_name="Information Retrieval",
            normalized_name="information retrieval",
            entity_type="task",
        )
    )

    relationship = relationship_repository.create(
        Relationship(
            source_entity_id=source.id,
            target_entity_id=target.id,
            relationship_type="IMPROVES",
        )
    )

    evidence = evidence_repository.create(
        RelationshipEvidence(
            relationship_id=relationship.id,
            chunk_id=chunk.id,
            evidence_text="Graph neural networks improve information retrieval.",
            confidence=0.92,
        )
    )

    by_relationship = evidence_repository.get_by_relationship(relationship.id)
    by_chunk = evidence_repository.get_by_chunk(chunk.id)

    assert len(by_relationship) == 1
    assert by_relationship[0].id == evidence.id
    assert len(by_chunk) == 1
    assert by_chunk[0].id == evidence.id
