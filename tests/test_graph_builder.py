from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import networkx as nx

from src.knowledge_graph import GraphBuilder


def create_entity(
    name="Graph Neural Network",
    entity_type="method",
):
    return SimpleNamespace(
        id=uuid4(),
        canonical_name=name,
        normalized_name=name.casefold(),
        entity_type=entity_type,
        description=f"Description of {name}",
        properties_json={"domain": "research"},
    )


def create_relationship(source_id, target_id, relationship_type="USED_IN"):
    return SimpleNamespace(
        id=uuid4(),
        source_entity_id=source_id,
        target_entity_id=target_id,
        relationship_type=relationship_type,
        description="Test relationship",
        properties_json={"confidence": 0.95},
    )


def create_builder(entities=None, relationships=None):
    entity_repository = Mock()
    relationship_repository = Mock()

    entity_repository.get_all.return_value = entities or []
    relationship_repository.get_all.return_value = relationships or []

    builder = GraphBuilder(
        entity_repository=entity_repository,
        relationship_repository=relationship_repository,
    )

    return builder, entity_repository, relationship_repository


def test_builds_graph_with_all_entities():
    entity1 = create_entity("Graph Neural Network")
    entity2 = create_entity("Deep Learning")

    builder, _, _ = create_builder(entities=[entity1, entity2])

    graph = builder.build_graph()

    assert isinstance(graph, nx.MultiDiGraph)
    assert graph.number_of_nodes() == 2
    assert entity1.id in graph
    assert entity2.id in graph


def test_stores_entity_metadata():
    entity = create_entity()

    builder, _, _ = create_builder(entities=[entity])

    graph = builder.build_graph()

    node_data = graph.nodes[entity.id]

    assert node_data["canonical_name"] == entity.canonical_name
    assert node_data["normalized_name"] == entity.normalized_name
    assert node_data["entity_type"] == entity.entity_type
    assert node_data["description"] == entity.description
    assert node_data["properties"] == entity.properties_json


def test_creates_directed_relationship_edge():
    source = create_entity("Graph Neural Network")
    target = create_entity("Deep Learning")
    relationship = create_relationship(source.id, target.id)

    builder, _, _ = create_builder(
        entities=[source, target],
        relationships=[relationship],
    )

    graph = builder.build_graph()

    assert graph.has_edge(source.id, target.id)
    assert not graph.has_edge(target.id, source.id)


def test_stores_relationship_metadata():
    source = create_entity()
    target = create_entity("Deep Learning")
    relationship = create_relationship(source.id, target.id)

    builder, _, _ = create_builder(
        entities=[source, target],
        relationships=[relationship],
    )

    graph = builder.build_graph()

    edge_data = graph[source.id][target.id][relationship.id]

    assert edge_data["relationship_id"] == relationship.id
    assert edge_data["relationship_type"] == "USED_IN"
    assert edge_data["description"] == "Test relationship"
    assert edge_data["properties"] == {"confidence": 0.95}


def test_supports_multiple_relationships_between_same_entities():
    source = create_entity()
    target = create_entity("Deep Learning")

    relationship1 = create_relationship(
        source.id,
        target.id,
        "USED_IN",
    )
    relationship2 = create_relationship(
        source.id,
        target.id,
        "BASED_ON",
    )

    builder, _, _ = create_builder(
        entities=[source, target],
        relationships=[relationship1, relationship2],
    )

    graph = builder.build_graph()

    assert graph.number_of_edges(source.id, target.id) == 2
    assert (
        graph[source.id][target.id][relationship1.id]["relationship_type"] == "USED_IN"
    )
    assert (
        graph[source.id][target.id][relationship2.id]["relationship_type"] == "BASED_ON"
    )


def test_skips_relationships_with_missing_endpoints():
    source = create_entity()
    missing_target_id = uuid4()

    relationship = create_relationship(source.id, missing_target_id)

    builder, _, _ = create_builder(
        entities=[source],
        relationships=[relationship],
    )

    graph = builder.build_graph()

    assert graph.number_of_nodes() == 1
    assert graph.number_of_edges() == 0


def test_returns_empty_graph_when_no_data_exists():
    builder, entity_repository, relationship_repository = create_builder()

    graph = builder.build_graph()

    assert isinstance(graph, nx.MultiDiGraph)
    assert graph.number_of_nodes() == 0
    assert graph.number_of_edges() == 0
    entity_repository.get_all.assert_called_once()
    relationship_repository.get_all.assert_called_once()
