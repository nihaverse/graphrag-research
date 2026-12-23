from uuid import uuid4

import networkx as nx
import pytest

from src.knowledge_graph.graph_traversal import GraphTraversalService


@pytest.fixture
def graph_data():
    graph = nx.MultiDiGraph()

    entity_a = uuid4()
    entity_b = uuid4()
    entity_c = uuid4()
    entity_d = uuid4()

    graph.add_nodes_from([entity_a, entity_b, entity_c, entity_d])

    relationship_1 = uuid4()
    relationship_2 = uuid4()
    relationship_3 = uuid4()
    relationship_4 = uuid4()

    graph.add_edge(
        entity_a,
        entity_b,
        key=relationship_1,
        relationship_id=relationship_1,
        relationship_type="USES",
        description="A uses B",
        properties={},
    )

    graph.add_edge(
        entity_b,
        entity_c,
        key=relationship_2,
        relationship_id=relationship_2,
        relationship_type="IMPROVES",
        description="B improves C",
        properties={},
    )

    graph.add_edge(
        entity_a,
        entity_b,
        key=relationship_3,
        relationship_id=relationship_3,
        relationship_type="DEPENDS_ON",
        description="A depends on B",
        properties={},
    )

    graph.add_edge(
        entity_d,
        entity_a,
        key=relationship_4,
        relationship_id=relationship_4,
        relationship_type="CITES",
        description="D cites A",
        properties={},
    )

    return {
        "graph": graph,
        "a": entity_a,
        "b": entity_b,
        "c": entity_c,
        "d": entity_d,
        "relationship_1": relationship_1,
        "relationship_2": relationship_2,
        "relationship_3": relationship_3,
    }


@pytest.fixture
def traversal_service():
    return GraphTraversalService()


def test_get_outgoing_neighbors(traversal_service, graph_data):
    result = traversal_service.get_neighbors(
        graph_data["graph"],
        graph_data["a"],
        direction="outgoing",
    )

    assert len(result) == 2
    assert all(item.entity_id == graph_data["b"] for item in result)
    assert all(item.direction == "outgoing" for item in result)


def test_get_incoming_neighbors(traversal_service, graph_data):
    result = traversal_service.get_neighbors(
        graph_data["graph"],
        graph_data["a"],
        direction="incoming",
    )

    assert len(result) == 1
    assert result[0].entity_id == graph_data["d"]
    assert result[0].relationship_type == "CITES"


def test_get_bidirectional_neighbors(traversal_service, graph_data):
    result = traversal_service.get_neighbors(
        graph_data["graph"],
        graph_data["a"],
        direction="both",
    )

    assert len(result) == 3


def test_neighbor_relationship_type_filter(traversal_service, graph_data):
    result = traversal_service.get_neighbors(
        graph_data["graph"],
        graph_data["a"],
        direction="outgoing",
        relationship_types={"uses"},
    )

    assert len(result) == 1
    assert result[0].relationship_type == "USES"


def test_missing_entity_returns_empty_neighbors(
    traversal_service,
    graph_data,
):
    result = traversal_service.get_neighbors(
        graph_data["graph"],
        uuid4(),
    )

    assert result == []


def test_invalid_direction_raises_error(traversal_service, graph_data):
    with pytest.raises(ValueError, match="direction"):
        traversal_service.get_neighbors(
            graph_data["graph"],
            graph_data["a"],
            direction="invalid",
        )


def test_find_two_hop_path(traversal_service, graph_data):
    result = traversal_service.find_paths(
        graph_data["graph"],
        graph_data["a"],
        graph_data["c"],
        max_depth=2,
    )

    assert len(result) == 2
    assert all(path.length == 2 for path in result)

    for path in result:
        assert path.nodes[0] == graph_data["a"]
        assert path.nodes[-1] == graph_data["c"]
        assert path.edges[0].target_id == graph_data["b"]


def test_find_paths_with_relationship_filter(
    traversal_service,
    graph_data,
):
    result = traversal_service.find_paths(
        graph_data["graph"],
        graph_data["a"],
        graph_data["c"],
        max_depth=2,
        relationship_types={"USES", "IMPROVES"},
    )

    assert len(result) == 1
    assert [edge.relationship_type for edge in result[0].edges] == [
        "USES",
        "IMPROVES",
    ]


def test_max_depth_limits_path_length(traversal_service, graph_data):
    result = traversal_service.find_paths(
        graph_data["graph"],
        graph_data["a"],
        graph_data["c"],
        max_depth=1,
    )

    assert result == []


def test_find_paths_preserves_parallel_relationships(
    traversal_service,
    graph_data,
):
    result = traversal_service.find_paths(
        graph_data["graph"],
        graph_data["a"],
        graph_data["b"],
        max_depth=1,
    )

    assert len(result) == 2

    relationship_ids = {path.edges[0].relationship_id for path in result}

    assert relationship_ids == {
        graph_data["relationship_1"],
        graph_data["relationship_3"],
    }


def test_find_paths_does_not_repeat_nodes(traversal_service, graph_data):
    graph = graph_data["graph"]

    graph.add_edge(
        graph_data["c"],
        graph_data["a"],
        key=uuid4(),
        relationship_id=uuid4(),
        relationship_type="CONNECTS_TO",
        description=None,
        properties={},
    )

    result = traversal_service.find_paths(
        graph,
        graph_data["a"],
        graph_data["c"],
        max_depth=3,
    )

    assert all(len(path.nodes) == len(set(path.nodes)) for path in result)


def test_find_paths_respects_max_paths(traversal_service, graph_data):
    result = traversal_service.find_paths(
        graph_data["graph"],
        graph_data["a"],
        graph_data["c"],
        max_depth=2,
        max_paths=1,
    )

    assert len(result) == 1


def test_invalid_max_depth_raises_error(traversal_service, graph_data):
    with pytest.raises(ValueError, match="max_depth"):
        traversal_service.find_paths(
            graph_data["graph"],
            graph_data["a"],
            graph_data["c"],
            max_depth=0,
        )


def test_invalid_max_paths_raises_error(traversal_service, graph_data):
    with pytest.raises(ValueError, match="max_paths"):
        traversal_service.find_paths(
            graph_data["graph"],
            graph_data["a"],
            graph_data["c"],
            max_paths=0,
        )


def test_same_source_and_target_returns_zero_length_path(
    traversal_service,
    graph_data,
):
    result = traversal_service.find_paths(
        graph_data["graph"],
        graph_data["a"],
        graph_data["a"],
    )

    assert len(result) == 1
    assert result[0].nodes == (graph_data["a"],)
    assert result[0].edges == ()
