import uuid
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from src.rag.answer_generator import AnswerGenerator
from src.rag.citation_handler import CitationHandler
from src.rag.context_builder import ContextBuilder, SourceCitation
from src.rag.exceptions import CitationValidationError
from src.rag.hybrid_retriever import HybridRetriever
from src.rag.retriever import RetrievedChunk
from src.storage.models import Chunk, Paper


def create_retrieved_chunk(db_session):
    paper = Paper(
        title="Graph Neural Networks for Research",
        authors=["Author One"],
        abstract="Research on graph neural networks.",
        publication_year=2025,
        doi="10.1234/test-paper",
        file_path="data/papers/test.pdf",
        file_hash=uuid.uuid4().hex,
        page_count=5,
    )

    db_session.add(paper)
    db_session.flush()

    chunk = Chunk(
        paper_id=paper.id,
        chunk_index=0,
        text="Graph neural networks model relationships between entities.",
        page_number=2,
        page_end=2,
        token_count=8,
    )

    db_session.add(chunk)
    db_session.flush()

    return RetrievedChunk(chunk=chunk, score=0.95)


def create_answer_generator(retrieved_chunks, llm_provider):
    retriever = SimpleNamespace(retrieve=lambda query, top_k: retrieved_chunks)

    return AnswerGenerator(
        retriever=retriever,
        context_builder=ContextBuilder(),
        llm_provider=llm_provider,
    )


def test_answer_generation_success(db_session):
    retrieved = create_retrieved_chunk(db_session)

    llm_provider = MagicMock()
    llm_provider.generate.return_value = (
        "Graph neural networks model entity relationships [Source 1]."
    )

    generator = create_answer_generator([retrieved], llm_provider)

    result = generator.answer("What do graph neural networks model?")

    assert "Graph neural networks model entity relationships" in result.answer
    assert len(result.sources) == 1
    assert len(result.cited_sources) == 1
    assert result.cited_sources[0].paper_title == ("Graph Neural Networks for Research")

    llm_provider.generate.assert_called_once()


def test_answer_generation_without_evidence(db_session):
    llm_provider = MagicMock()

    generator = create_answer_generator([], llm_provider)

    result = generator.answer("What is GraphRAG?")

    assert result.answer == generator.NO_EVIDENCE_MESSAGE
    assert result.sources == []
    assert result.cited_sources == []

    llm_provider.generate.assert_not_called()


def test_answer_generation_rejects_invalid_citation(db_session):
    retrieved = create_retrieved_chunk(db_session)

    llm_provider = MagicMock()
    llm_provider.generate.return_value = "This claim is supported by [Source 99]."

    generator = create_answer_generator([retrieved], llm_provider)

    with pytest.raises(CitationValidationError, match="unknown citation"):
        generator.answer("Explain graph neural networks.")


def test_citation_handler_removes_duplicate_references(db_session):
    retrieved = create_retrieved_chunk(db_session)

    source = SourceCitation(
        chunk_id=retrieved.chunk.id,
        paper_id=retrieved.chunk.paper_id,
        paper_title=retrieved.chunk.paper.title,
        authors=retrieved.chunk.paper.authors,
        publication_year=retrieved.chunk.paper.publication_year,
        doi=retrieved.chunk.paper.doi,
        page_number=retrieved.chunk.page_number,
        page_end=retrieved.chunk.page_end,
        relevance_score=retrieved.score,
    )

    result = CitationHandler().extract_citations(
        "Claim A [Source 1]. Claim B [Source 1].",
        [source],
    )

    assert len(result) == 1
    assert result[0].chunk_id == source.chunk_id


def test_citation_handler_extracts_grouped_references():
    handler = CitationHandler()

    sources = [
        SourceCitation(
            chunk_id=uuid4(),
            paper_id=uuid4(),
            paper_title=f"Paper {i}",
            authors=[],
            publication_year=2024,
            doi=None,
            page_number=i,
            page_end=i,
            relevance_score=0.9,
        )
        for i in range(1, 4)
    ]

    answer = "GraphRAG uses communities [Source 1, Source 2]."

    cited_sources = handler.extract_citations(answer, sources)

    assert len(cited_sources) == 2
    assert cited_sources == sources[:2]


def test_hybrid_answer_generation_preserves_graph_source_citations(db_session):
    retrieved = create_retrieved_chunk(db_session)
    entity_id = uuid4()

    vector_retriever = SimpleNamespace(
        retrieve=lambda query, top_k: [],
    )

    graph_retriever = SimpleNamespace(
        retrieve=lambda entity_ids, max_depth: [retrieved],
    )

    query_entity_resolver = SimpleNamespace(
        resolve=lambda query: SimpleNamespace(
            entity_ids=[entity_id],
        ),
    )

    hybrid_retriever = HybridRetriever(
        vector_retriever=vector_retriever,
        graph_retriever=graph_retriever,
        query_entity_resolver=query_entity_resolver,
    )

    llm_provider = MagicMock()
    llm_provider.generate.return_value = (
        "Graph neural networks model relationships between entities [Source 1]."
    )

    generator = AnswerGenerator(
        retriever=hybrid_retriever,
        context_builder=ContextBuilder(),
        llm_provider=llm_provider,
    )

    result = generator.answer("What do graph neural networks model?")

    # Answer generation succeeds.
    assert "Graph neural networks model relationships" in result.answer

    # Original graph-retrieved chunk is preserved.
    assert len(result.sources) == 1
    assert result.sources[0].chunk_id == retrieved.chunk.id

    # Original paper metadata is preserved.
    source = result.sources[0]

    assert source.paper_id == retrieved.chunk.paper_id
    assert source.paper_title == retrieved.chunk.paper.title
    assert source.doi == retrieved.chunk.paper.doi
    assert source.page_number == retrieved.chunk.page_number

    # Citation validation identifies the correct source.
    assert len(result.cited_sources) == 1
    assert result.cited_sources[0].chunk_id == retrieved.chunk.id

    # LLM receives the original passage and paper metadata.
    prompt = llm_provider.generate.call_args.kwargs["prompt"]

    assert retrieved.chunk.text in prompt
    assert retrieved.chunk.paper.title in prompt
    assert str(retrieved.chunk.page_number) in prompt
