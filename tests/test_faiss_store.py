from uuid import uuid4

import pytest

from src.vector_store.exceptions import (
    VectorStoreDimensionError,
    VectorStoreError,
)
from src.vector_store.faiss_store import FAISSVectorStore


@pytest.fixture
def store(tmp_path):
    return FAISSVectorStore(
        index_dir=tmp_path,
        dimensions=3,
    )


def test_add_and_search_embeddings(store):
    chunk_a = uuid4()
    chunk_b = uuid4()

    store.add_embeddings(
        chunk_ids=[chunk_a, chunk_b],
        embeddings=[
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
    )

    results = store.search(
        query_embedding=[1.0, 0.0, 0.0],
        top_k=2,
    )

    assert store.total_vectors == 2
    assert len(results) == 2
    assert results[0].chunk_id == chunk_a
    assert results[0].score == pytest.approx(1.0)


def test_empty_search_returns_empty_results(store):
    results = store.search([1.0, 0.0, 0.0])

    assert results == []


def test_add_empty_embeddings_does_nothing(store):
    store.add_embeddings([], [])

    assert store.total_vectors == 0


def test_reject_mismatched_chunk_and_embedding_counts(store):
    with pytest.raises(VectorStoreError):
        store.add_embeddings(
            chunk_ids=[uuid4()],
            embeddings=[],
        )


def test_reject_wrong_embedding_dimensions(store):
    with pytest.raises(VectorStoreDimensionError):
        store.add_embeddings(
            chunk_ids=[uuid4()],
            embeddings=[[1.0, 0.0]],
        )


def test_reject_zero_vector(store):
    with pytest.raises(VectorStoreError):
        store.add_embeddings(
            chunk_ids=[uuid4()],
            embeddings=[[0.0, 0.0, 0.0]],
        )


def test_replace_existing_chunk_embedding(store):
    chunk_id = uuid4()

    store.add_embeddings(
        chunk_ids=[chunk_id],
        embeddings=[[1.0, 0.0, 0.0]],
    )

    store.add_embeddings(
        chunk_ids=[chunk_id],
        embeddings=[[0.0, 1.0, 0.0]],
    )

    results = store.search([0.0, 1.0, 0.0])

    assert store.total_vectors == 1
    assert len(results) == 1
    assert results[0].chunk_id == chunk_id
    assert results[0].score == pytest.approx(1.0)


def test_save_and_reload_index(tmp_path):
    chunk_a = uuid4()
    chunk_b = uuid4()

    store = FAISSVectorStore(tmp_path, dimensions=3)

    store.add_embeddings(
        chunk_ids=[chunk_a, chunk_b],
        embeddings=[
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ],
    )

    store.save()

    loaded_store = FAISSVectorStore(
        index_dir=tmp_path,
        dimensions=3,
    )

    results = loaded_store.search([1.0, 0.0, 0.0], top_k=2)

    assert loaded_store.total_vectors == 2
    assert results[0].chunk_id == chunk_a


def test_reject_dimension_mismatch_when_loading(tmp_path):
    store = FAISSVectorStore(tmp_path, dimensions=3)
    store.add_embeddings([uuid4()], [[1.0, 0.0, 0.0]])
    store.save()

    with pytest.raises(VectorStoreDimensionError):
        FAISSVectorStore(tmp_path, dimensions=4)


def test_reject_duplicate_chunk_ids_in_batch(store):
    chunk_id = uuid4()

    with pytest.raises(VectorStoreError):
        store.add_embeddings(
            chunk_ids=[chunk_id, chunk_id],
            embeddings=[
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
        )
