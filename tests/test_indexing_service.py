from types import SimpleNamespace
from uuid import uuid4

import pytest

from src.vector_store.faiss_store import FAISSVectorStore
from src.vector_store.indexing_service import VectorIndexingService


class MockEmbeddingProvider:
    dimensions = 3
    model_name = "mock-model"

    def embed_documents(self, texts):
        return [
            [1.0, 0.0, 0.0] if "first" in text else [0.0, 1.0, 0.0] for text in texts
        ]

    def embed_query(self, text):
        return [1.0, 0.0, 0.0]


@pytest.fixture
def service(tmp_path):
    provider = MockEmbeddingProvider()
    store = FAISSVectorStore(tmp_path, dimensions=3)

    return VectorIndexingService(provider, store)


def test_index_chunks(service):
    chunks = [
        SimpleNamespace(id=uuid4(), text="first chunk"),
        SimpleNamespace(id=uuid4(), text="second chunk"),
    ]

    count = service.index_chunks(chunks)

    assert count == 2
    assert service.vector_store.total_vectors == 2


def test_index_empty_chunks(service):
    count = service.index_chunks([])

    assert count == 0
    assert service.vector_store.total_vectors == 0


def test_search_query(service):
    chunk_id = uuid4()

    chunks = [
        SimpleNamespace(id=chunk_id, text="first chunk"),
    ]

    service.index_chunks(chunks)

    results = service.search("research question", top_k=1)

    assert len(results) == 1
    assert results[0].chunk_id == chunk_id


def test_dimension_mismatch_raises_error(tmp_path):
    provider = MockEmbeddingProvider()
    store = FAISSVectorStore(tmp_path, dimensions=768)

    with pytest.raises(ValueError, match="dimensions must match"):
        VectorIndexingService(provider, store)
