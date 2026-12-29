from types import SimpleNamespace
from uuid import uuid4

import pytest

from src.vector_store.faiss_store import FAISSVectorStore
from src.vector_store.indexing_service import VectorIndexingService


class MockEmbeddingProvider:
    dimensions = 3
    model_name = "mock-model"

    def __init__(self):
        self.document_calls = []

    def embed_documents(self, texts):
        self.document_calls.append(texts)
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


def test_index_chunks_skips_already_indexed_chunks(service):
    chunk_id = uuid4()
    chunk = SimpleNamespace(id=chunk_id, text="first chunk")

    first_count = service.index_chunks([chunk])
    second_count = service.index_chunks([chunk])

    assert first_count == 1
    assert second_count == 0
    assert service.vector_store.total_vectors == 1
    assert len(service.embedding_provider.document_calls) == 1


def test_index_chunks_indexes_only_missing_chunks(service):
    existing_chunk = SimpleNamespace(id=uuid4(), text="first chunk")
    new_chunk = SimpleNamespace(id=uuid4(), text="second chunk")

    service.index_chunks([existing_chunk])
    count = service.index_chunks([existing_chunk, new_chunk])

    assert count == 1
    assert service.vector_store.total_vectors == 2
    assert len(service.embedding_provider.document_calls) == 2
    assert service.embedding_provider.document_calls[1] == ["second chunk"]


def test_index_chunks_skips_embedding_when_all_chunks_exist(service):
    chunks = [
        SimpleNamespace(id=uuid4(), text="first chunk"),
        SimpleNamespace(id=uuid4(), text="second chunk"),
    ]

    service.index_chunks(chunks)
    service.embedding_provider.document_calls.clear()

    count = service.index_chunks(chunks)

    assert count == 0
    assert service.embedding_provider.document_calls == []
    assert service.vector_store.total_vectors == 2


def test_index_chunks_processes_multiple_batches(tmp_path):
    provider = MockEmbeddingProvider()
    store = FAISSVectorStore(tmp_path, dimensions=3)
    service = VectorIndexingService(provider, store, batch_size=2)

    chunks = [SimpleNamespace(id=uuid4(), text=f"chunk {i}") for i in range(5)]

    count = service.index_chunks(chunks)

    assert count == 5
    assert [len(call) for call in provider.document_calls] == [2, 2, 1]
    assert store.total_vectors == 5


def test_index_chunks_saves_after_each_batch(tmp_path):
    provider = MockEmbeddingProvider()
    store = FAISSVectorStore(tmp_path, dimensions=3)
    service = VectorIndexingService(provider, store, batch_size=2)

    chunks = [SimpleNamespace(id=uuid4(), text=f"chunk {i}") for i in range(5)]

    save_count = 0
    original_save = store.save

    def tracked_save():
        nonlocal save_count
        save_count += 1
        original_save()

    store.save = tracked_save

    service.index_chunks(chunks)

    assert save_count == 3


def test_index_chunks_resumes_after_partial_failure(tmp_path):
    provider = MockEmbeddingProvider()
    store = FAISSVectorStore(tmp_path, dimensions=3)
    service = VectorIndexingService(provider, store, batch_size=2)

    chunks = [SimpleNamespace(id=uuid4(), text=f"chunk {i}") for i in range(5)]

    original_embed = provider.embed_documents
    call_count = 0

    def fail_on_second_batch(texts):
        nonlocal call_count
        call_count += 1

        if call_count == 2:
            raise RuntimeError("Simulated embedding failure")

        return original_embed(texts)

    provider.embed_documents = fail_on_second_batch

    with pytest.raises(RuntimeError, match="Simulated embedding failure"):
        service.index_chunks(chunks)

    assert store.total_vectors == 2

    provider.embed_documents = original_embed

    count = service.index_chunks(chunks)

    assert count == 3
    assert store.total_vectors == 5


def test_index_chunks_waits_between_batches(tmp_path, monkeypatch):
    provider = MockEmbeddingProvider()
    store = FAISSVectorStore(tmp_path, dimensions=3)

    service = VectorIndexingService(
        provider,
        store,
        batch_size=2,
        batch_delay_seconds=15.0,
    )

    sleep_calls = []
    monkeypatch.setattr(
        "src.vector_store.indexing_service.time.sleep",
        lambda seconds: sleep_calls.append(seconds),
    )

    chunks = [SimpleNamespace(id=uuid4(), text=f"chunk {i}") for i in range(5)]

    service.index_chunks(chunks)

    assert sleep_calls == [15.0, 15.0]


def test_index_chunks_does_not_wait_after_final_batch(tmp_path, monkeypatch):
    provider = MockEmbeddingProvider()
    store = FAISSVectorStore(tmp_path, dimensions=3)

    service = VectorIndexingService(
        provider,
        store,
        batch_size=2,
        batch_delay_seconds=15.0,
    )

    sleep_calls = []
    monkeypatch.setattr(
        "src.vector_store.indexing_service.time.sleep",
        lambda seconds: sleep_calls.append(seconds),
    )

    chunks = [SimpleNamespace(id=uuid4(), text=f"chunk {i}") for i in range(4)]

    service.index_chunks(chunks)

    assert sleep_calls == [15.0]


def test_index_chunks_zero_delay_disables_waiting(tmp_path, monkeypatch):
    provider = MockEmbeddingProvider()
    store = FAISSVectorStore(tmp_path, dimensions=3)

    service = VectorIndexingService(
        provider,
        store,
        batch_size=2,
        batch_delay_seconds=0,
    )

    sleep_calls = []
    monkeypatch.setattr(
        "src.vector_store.indexing_service.time.sleep",
        lambda seconds: sleep_calls.append(seconds),
    )

    chunks = [SimpleNamespace(id=uuid4(), text=f"chunk {i}") for i in range(5)]

    service.index_chunks(chunks)

    assert sleep_calls == []


def test_negative_batch_delay_raises_error(tmp_path):
    provider = MockEmbeddingProvider()
    store = FAISSVectorStore(tmp_path, dimensions=3)

    with pytest.raises(ValueError, match="Batch delay must be non-negative"):
        VectorIndexingService(
            provider,
            store,
            batch_delay_seconds=-1,
        )
