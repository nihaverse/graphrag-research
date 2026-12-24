from types import SimpleNamespace
from uuid import uuid4

import pytest

from src.rag.hybrid_retriever import HybridRetriever
from src.rag.retriever import RetrievedChunk


def create_retrieved_chunk(chunk_id=None, score=0.9):
    chunk = SimpleNamespace(id=chunk_id or uuid4())

    return RetrievedChunk(
        chunk=chunk,
        score=score,
    )


def create_hybrid_retriever(
    vector_results=None,
    graph_results=None,
    entity_ids=None,
):
    vector_retriever = SimpleNamespace(
        retrieve=lambda query, top_k: vector_results or []
    )

    graph_retriever = SimpleNamespace(
        retrieve=lambda entity_ids, max_depth: graph_results or []
    )

    query_entity_resolver = SimpleNamespace(
        resolve=lambda query: SimpleNamespace(entity_ids=entity_ids or [])
    )

    return HybridRetriever(
        vector_retriever=vector_retriever,
        graph_retriever=graph_retriever,
        query_entity_resolver=query_entity_resolver,
    )


def test_fuses_vector_and_graph_results():
    shared_id = uuid4()
    vector_only_id = uuid4()
    graph_only_id = uuid4()

    vector_results = [
        create_retrieved_chunk(shared_id),
        create_retrieved_chunk(vector_only_id),
    ]

    graph_results = [
        create_retrieved_chunk(shared_id),
        create_retrieved_chunk(graph_only_id),
    ]

    retriever = create_hybrid_retriever(
        vector_results=vector_results,
        graph_results=graph_results,
        entity_ids=[uuid4()],
    )

    results = retriever.retrieve("Graph Neural Network")

    assert len(results) == 3
    assert results[0].chunk.id == shared_id


def test_duplicate_chunks_receive_combined_rrf_scores():
    shared_id = uuid4()

    vector_results = [
        create_retrieved_chunk(shared_id),
    ]

    graph_results = [
        create_retrieved_chunk(shared_id),
    ]

    retriever = create_hybrid_retriever(
        vector_results=vector_results,
        graph_results=graph_results,
        entity_ids=[uuid4()],
    )

    results = retriever.retrieve("Graph Neural Network")

    expected_score = (1 / 61) + (1 / 61)

    assert len(results) == 1
    assert results[0].chunk.id == shared_id
    assert results[0].score == pytest.approx(expected_score)


def test_results_are_sorted_by_fused_score():
    first_id = uuid4()
    second_id = uuid4()

    vector_results = [
        create_retrieved_chunk(first_id),
        create_retrieved_chunk(second_id),
    ]

    graph_results = [
        create_retrieved_chunk(second_id),
    ]

    retriever = create_hybrid_retriever(
        vector_results=vector_results,
        graph_results=graph_results,
        entity_ids=[uuid4()],
    )

    results = retriever.retrieve("Graph Neural Network")

    assert results[0].chunk.id == second_id
    assert results[1].chunk.id == first_id
    assert results[0].score > results[1].score


def test_returns_only_top_k_results():
    vector_results = [create_retrieved_chunk(uuid4()) for _ in range(5)]

    retriever = create_hybrid_retriever(
        vector_results=vector_results,
    )

    results = retriever.retrieve(
        query="Research papers",
        top_k=2,
    )

    assert len(results) == 2


def test_uses_vector_only_when_no_query_entities_match():
    vector_results = [
        create_retrieved_chunk(),
        create_retrieved_chunk(),
    ]

    retriever = create_hybrid_retriever(
        vector_results=vector_results,
        entity_ids=[],
    )

    results = retriever.retrieve("Unrelated question")

    assert len(results) == 2


def test_preserves_vector_results_when_graph_results_are_empty():
    vector_results = [
        create_retrieved_chunk(),
    ]

    retriever = create_hybrid_retriever(
        vector_results=vector_results,
        graph_results=[],
        entity_ids=[uuid4()],
    )

    results = retriever.retrieve("Graph Neural Network")

    assert len(results) == 1
    assert results[0].chunk.id == vector_results[0].chunk.id


def test_supports_graph_only_results():
    graph_results = [
        create_retrieved_chunk(),
    ]

    retriever = create_hybrid_retriever(
        vector_results=[],
        graph_results=graph_results,
        entity_ids=[uuid4()],
    )

    results = retriever.retrieve("Graph Neural Network")

    assert len(results) == 1
    assert results[0].chunk.id == graph_results[0].chunk.id


def test_rejects_empty_query():
    retriever = create_hybrid_retriever()

    with pytest.raises(ValueError, match="Query cannot be empty"):
        retriever.retrieve("   ")


def test_rejects_invalid_top_k():
    retriever = create_hybrid_retriever()

    with pytest.raises(ValueError, match="top_k must be positive"):
        retriever.retrieve("Research papers", top_k=0)


def test_rejects_invalid_graph_depth():
    with pytest.raises(
        ValueError,
        match="max_graph_depth must be at least 1",
    ):
        HybridRetriever(
            vector_retriever=None,
            graph_retriever=None,
            query_entity_resolver=None,
            max_graph_depth=0,
        )
