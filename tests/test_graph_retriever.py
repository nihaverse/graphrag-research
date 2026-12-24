from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import networkx as nx
import pytest

from src.knowledge_graph.graph_traversal import GraphTraversalService
from src.rag.graph_retriever import GraphRetriever


@pytest.fixture
def graph_retriever_data():
    entity_a = uuid4()
    entity_b = uuid4()
    entity_c = uuid4()
    unknown_entity = uuid4()

    relationship_1 = uuid4()
    relationship_2 = uuid4()

    chunk_1 = SimpleNamespace(id=uuid4())
    chunk_2 = SimpleNamespace(id=uuid4())
    chunk_3 = SimpleNamespace(id=uuid4())

    graph = nx.MultiDiGraph()

    graph.add_nodes_from([entity_a, entity_b, entity_c])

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

    graph_builder = Mock()
    graph_builder.build_graph.return_value = graph

    mention_repository = Mock()
    mention_repository.get_by_entity.side_effect = lambda entity_id: {
        entity_a: [
            SimpleNamespace(chunk_id=chunk_1.id),
        ],
        entity_b: [
            SimpleNamespace(chunk_id=chunk_2.id),
        ],
        entity_c: [
            SimpleNamespace(chunk_id=chunk_3.id),
        ],
    }.get(entity_id, [])

    evidence_repository = Mock()
    evidence_repository.get_by_relationship.side_effect = lambda relationship_id: {
        relationship_1: [
            SimpleNamespace(chunk_id=chunk_2.id),
        ],
        relationship_2: [
            SimpleNamespace(chunk_id=chunk_3.id),
        ],
    }.get(relationship_id, [])

    chunks = [chunk_1, chunk_2, chunk_3]

    chunk_repository = Mock()
    chunk_repository.get_by_ids.side_effect = lambda chunk_ids: [
        chunk for chunk in chunks if chunk.id in chunk_ids
    ]

    retriever = GraphRetriever(
        graph_builder=graph_builder,
        graph_traversal=GraphTraversalService(),
        entity_mention_repository=mention_repository,
        relationship_evidence_repository=evidence_repository,
        chunk_repository=chunk_repository,
    )

    return {
        "retriever": retriever,
        "graph": graph,
        "entity_a": entity_a,
        "entity_b": entity_b,
        "entity_c": entity_c,
        "unknown_entity": unknown_entity,
        "relationship_1": relationship_1,
        "relationship_2": relationship_2,
        "chunk_1": chunk_1,
        "chunk_2": chunk_2,
        "chunk_3": chunk_3,
        "graph_builder": graph_builder,
        "mention_repository": mention_repository,
        "evidence_repository": evidence_repository,
        "chunk_repository": chunk_repository,
    }


def test_retrieves_direct_entity_mentions(graph_retriever_data):
    data = graph_retriever_data

    result = data["retriever"].retrieve(
        entity_ids=[data["entity_a"]],
        max_depth=1,
    )

    retrieved_ids = {item.chunk.id for item in result}

    assert data["chunk_1"].id in retrieved_ids
    scores = {item.chunk.id: item.score for item in result}
    assert scores[data["chunk_1"].id] == 1.0


def test_retrieves_relationship_evidence(graph_retriever_data):
    data = graph_retriever_data

    result = data["retriever"].retrieve(
        entity_ids=[data["entity_a"]],
        max_depth=1,
    )

    scores = {item.chunk.id: item.score for item in result}

    assert scores[data["chunk_2"].id] == 1.5


def test_supports_multi_hop_retrieval(graph_retriever_data):
    data = graph_retriever_data

    result = data["retriever"].retrieve(
        entity_ids=[data["entity_a"]],
        max_depth=2,
    )

    scores = {item.chunk.id: item.score for item in result}

    assert data["chunk_3"].id in scores
    assert scores[data["chunk_3"].id] == 0.75


def test_retains_highest_score_for_duplicate_chunks(graph_retriever_data):
    data = graph_retriever_data

    result = data["retriever"].retrieve(
        entity_ids=[data["entity_a"]],
        max_depth=1,
    )

    chunk_2_results = [item for item in result if item.chunk.id == data["chunk_2"].id]

    assert len(chunk_2_results) == 1
    assert chunk_2_results[0].score == 1.5


def test_returns_empty_for_unknown_entity(graph_retriever_data):
    data = graph_retriever_data

    result = data["retriever"].retrieve(
        entity_ids=[data["unknown_entity"]],
    )

    assert result == []
    data["chunk_repository"].get_by_ids.assert_not_called()


def test_returns_empty_for_no_entity_ids(graph_retriever_data):
    data = graph_retriever_data

    result = data["retriever"].retrieve(entity_ids=[])

    assert result == []
    data["graph_builder"].build_graph.assert_not_called()


def test_invalid_max_depth_raises_error(graph_retriever_data):
    data = graph_retriever_data

    with pytest.raises(ValueError, match="max_depth"):
        data["retriever"].retrieve(
            entity_ids=[data["entity_a"]],
            max_depth=0,
        )


def test_results_are_sorted_by_score(graph_retriever_data):
    data = graph_retriever_data

    result = data["retriever"].retrieve(
        entity_ids=[data["entity_a"]],
        max_depth=2,
    )

    scores = [item.score for item in result]

    assert scores == sorted(scores, reverse=True)
