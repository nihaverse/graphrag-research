from dataclasses import dataclass
from typing import Protocol

from src.llm.base import LLMProvider
from src.rag.citation_handler import CitationHandler
from src.rag.context_builder import ContextBuilder, SourceCitation
from src.rag.exceptions import RAGError
from src.rag.prompts import SYSTEM_INSTRUCTION, build_rag_prompt
from src.rag.retriever import RetrievedChunk


class ChunkRetriever(Protocol):
    """Interface shared by vector and hybrid retrievers."""

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Retrieve relevant research-paper chunks."""
        ...


@dataclass
class RAGAnswer:
    """Final answer with retrieved and cited paper sources."""

    answer: str
    sources: list[SourceCitation]
    cited_sources: list[SourceCitation]


class AnswerGenerator:
    """Generate evidence-grounded answers using configurable retrieval."""

    NO_EVIDENCE_MESSAGE = (
        "I could not find sufficient relevant information in the "
        "indexed research papers to answer this question."
    )

    def __init__(
        self,
        retriever: ChunkRetriever,
        context_builder: ContextBuilder,
        llm_provider: LLMProvider,
        citation_handler: CitationHandler | None = None,
    ):
        self.retriever = retriever
        self.context_builder = context_builder
        self.llm_provider = llm_provider
        self.citation_handler = citation_handler or CitationHandler()

    def answer(self, question: str, top_k: int = 5) -> RAGAnswer:
        """Retrieve evidence, generate an answer, and validate citations."""

        if not question.strip():
            raise ValueError("Question cannot be empty.")

        retrieved_chunks = self.retriever.retrieve(
            query=question,
            top_k=top_k,
        )

        built_context = self.context_builder.build(retrieved_chunks)

        if not built_context.context:
            return RAGAnswer(
                answer=self.NO_EVIDENCE_MESSAGE,
                sources=[],
                cited_sources=[],
            )

        prompt = build_rag_prompt(
            question=question,
            context=built_context.context,
        )

        generated_answer = self.llm_provider.generate(
            prompt=prompt,
            system_instruction=SYSTEM_INSTRUCTION,
        )

        if not generated_answer.strip():
            raise RAGError("LLM returned an empty answer.")

        cited_sources = self.citation_handler.extract_citations(
            answer=generated_answer,
            sources=built_context.sources,
        )

        return RAGAnswer(
            answer=generated_answer,
            sources=built_context.sources,
            cited_sources=cited_sources,
        )
