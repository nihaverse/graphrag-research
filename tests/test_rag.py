import uuid
from types import SimpleNamespace

import pytest

from src.rag.context_builder import ContextBuilder
from src.rag.retriever import Retriever
from src.storage.models import Chunk, Paper
from src.storage.repositories import ChunkRepository
from src.vector_store.faiss_store import VectorSearchResult


def create_test_paper():
    return Paper(
        title="Graph Neural Networks for Research",
        authors=["Author One", "Author Two"],
        abstract="A paper about graph neural networks.",
        publication_year=2025,
        doi="10.1234/test-paper",
        file_path="data/papers/test.pdf",
        file_hash=uuid.uuid4().hex,
        page_count=10,
    )


def test_retriever_returns_chunks_in_search_ranking_order(db_session):
    paper = create_test_paper()
    db_session.add(paper)
    db_session.flush()

    first_chunk = Chunk(
        paper_id=paper.id,
        chunk_index=0,
        text="First research passage.",
        page_number=1,
        token_count=4,
    )
    second_chunk = Chunk(
        paper_id=paper.id,
        chunk_index=1,
        text="Second research passage.",
        page_number=2,
        token_count=4,
    )
    db_session.add_all([first_chunk, second_chunk])
    db_session.flush()

    # Deliberately return the second chunk first to test ranking preservation.
    indexing_service = SimpleNamespace(
        search=lambda query, top_k: [
            VectorSearchResult(chunk_id=second_chunk.id, score=0.95),
            VectorSearchResult(chunk_id=first_chunk.id, score=0.80),
        ]
    )

    retriever = Retriever(
        indexing_service=indexing_service,
        chunk_repository=ChunkRepository(db_session),
    )

    results = retriever.retrieve("graph neural networks", top_k=2)

    assert len(results) == 2
    assert results[0].chunk.id == second_chunk.id
    assert results[0].score == 0.95
    assert results[1].chunk.id == first_chunk.id
    assert results[1].score == 0.80


def test_retriever_returns_empty_list_when_no_results(db_session):
    indexing_service = SimpleNamespace(search=lambda query, top_k: [])

    retriever = Retriever(
        indexing_service=indexing_service,
        chunk_repository=ChunkRepository(db_session),
    )

    assert retriever.retrieve("unknown topic") == []


def test_retriever_rejects_empty_query(db_session):
    indexing_service = SimpleNamespace(search=lambda query, top_k: [])

    retriever = Retriever(
        indexing_service=indexing_service,
        chunk_repository=ChunkRepository(db_session),
    )

    with pytest.raises(ValueError, match="Query cannot be empty"):
        retriever.retrieve("   ")


def test_retriever_rejects_invalid_top_k(db_session):
    indexing_service = SimpleNamespace(search=lambda query, top_k: [])

    retriever = Retriever(
        indexing_service=indexing_service,
        chunk_repository=ChunkRepository(db_session),
    )

    with pytest.raises(ValueError, match="top_k must be positive"):
        retriever.retrieve("research question", top_k=0)


def test_context_builder_includes_paper_and_page_metadata(db_session):
    paper = create_test_paper()
    db_session.add(paper)
    db_session.flush()

    chunk = Chunk(
        paper_id=paper.id,
        chunk_index=0,
        text="Graph neural networks represent relationships.",
        page_number=3,
        page_end=4,
        token_count=6,
    )
    db_session.add(chunk)
    db_session.flush()

    retrieved_chunks = [SimpleNamespace(chunk=chunk, score=0.92)]

    result = ContextBuilder().build(retrieved_chunks)

    assert "Graph Neural Networks for Research" in result.context
    assert "Author One, Author Two" in result.context
    assert "Pages: 3-4" in result.context
    assert "Graph neural networks represent relationships." in result.context

    assert len(result.sources) == 1
    source = result.sources[0]
    assert source.chunk_id == chunk.id
    assert source.paper_id == paper.id
    assert source.paper_title == paper.title
    assert source.doi == paper.doi
    assert source.page_number == 3
    assert source.page_end == 4
    assert source.relevance_score == 0.92


def test_context_builder_handles_empty_results():
    result = ContextBuilder().build([])

    assert result.context == ""
    assert result.sources == []
