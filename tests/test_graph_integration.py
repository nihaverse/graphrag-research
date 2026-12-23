from uuid import uuid4

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from src.knowledge_graph.graph_builder import GraphBuilder
from src.knowledge_graph.graph_traversal import GraphTraversalService
from src.storage.models import Base, Entity, Relationship
from src.storage.repositories import EntityRepository, RelationshipRepository


@pytest.fixture
def db_session():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    Base.metadata.create_all(engine)

    with Session(engine) as session:
        yield session

    engine.dispose()


def test_graph_construction_and_traversal_integration(db_session):
    # Arrange: create three entities.
    entity_a = Entity(
        id=uuid4(),
        canonical_name="Graph Neural Network",
        normalized_name="graph neural network",
        entity_type="METHOD",
        description="A graph-based learning method.",
    )

    entity_b = Entity(
        id=uuid4(),
        canonical_name="Node Embedding",
        normalized_name="node embedding",
        entity_type="CONCEPT",
        description="A representation of graph nodes.",
    )

    entity_c = Entity(
        id=uuid4(),
        canonical_name="Knowledge Graph",
        normalized_name="knowledge graph",
        entity_type="CONCEPT",
        description="A structured graph of entities.",
    )

    db_session.add_all([entity_a, entity_b, entity_c])
    db_session.flush()

    # Arrange: create directed relationships.
    relationship_ab = Relationship(
        id=uuid4(),
        source_entity_id=entity_a.id,
        target_entity_id=entity_b.id,
        relationship_type="USES",
        description="Graph Neural Network uses node embeddings.",
    )

    relationship_bc = Relationship(
        id=uuid4(),
        source_entity_id=entity_b.id,
        target_entity_id=entity_c.id,
        relationship_type="APPLIED_TO",
        description="Node embeddings are applied to knowledge graphs.",
    )

    db_session.add_all([relationship_ab, relationship_bc])
    db_session.flush()

    # Act: build the graph using real repositories.
    entity_repository = EntityRepository(db_session)
    relationship_repository = RelationshipRepository(db_session)

    graph_builder = GraphBuilder(
        entity_repository=entity_repository,
        relationship_repository=relationship_repository,
    )

    graph = graph_builder.build_graph()

    # Assert: verify graph construction.
    assert graph.number_of_nodes() == 3
    assert graph.number_of_edges() == 2

    assert graph.has_node(entity_a.id)
    assert graph.has_node(entity_b.id)
    assert graph.has_node(entity_c.id)

    assert graph.has_edge(
        entity_a.id,
        entity_b.id,
        relationship_ab.id,
    )

    assert graph.has_edge(
        entity_b.id,
        entity_c.id,
        relationship_bc.id,
    )

    # Act: traverse the constructed graph.
    traversal_service = GraphTraversalService()

    paths = traversal_service.find_paths(
        graph=graph,
        source_id=entity_a.id,
        target_id=entity_c.id,
        max_depth=2,
    )

    # Assert: verify the multi-hop path.
    assert len(paths) == 1

    path = paths[0]

    assert path.nodes == (
        entity_a.id,
        entity_b.id,
        entity_c.id,
    )

    assert path.length == 2

    assert path.edges[0].relationship_id == relationship_ab.id
    assert path.edges[0].relationship_type == "USES"

    assert path.edges[1].relationship_id == relationship_bc.id
    assert path.edges[1].relationship_type == "APPLIED_TO"


def test_graph_traversal_returns_neighbors_from_database_graph(db_session):
    entity_a = Entity(
        id=uuid4(),
        canonical_name="Transformer",
        normalized_name="transformer",
        entity_type="METHOD",
    )

    entity_b = Entity(
        id=uuid4(),
        canonical_name="Attention Mechanism",
        normalized_name="attention mechanism",
        entity_type="CONCEPT",
    )

    db_session.add_all([entity_a, entity_b])
    db_session.flush()

    relationship = Relationship(
        id=uuid4(),
        source_entity_id=entity_a.id,
        target_entity_id=entity_b.id,
        relationship_type="USES",
    )

    db_session.add(relationship)
    db_session.flush()

    graph = GraphBuilder(
        EntityRepository(db_session),
        RelationshipRepository(db_session),
    ).build_graph()

    neighbors = GraphTraversalService().get_neighbors(
        graph,
        entity_a.id,
        direction="outgoing",
    )

    assert len(neighbors) == 1
    assert neighbors[0].entity_id == entity_b.id
    assert neighbors[0].relationship_id == relationship.id
    assert neighbors[0].relationship_type == "USES"
