from dataclasses import dataclass
from uuid import UUID

from src.rag.retriever import RetrievedChunk


@dataclass
class SourceCitation:
    """Citation metadata for a retrieved research-paper passage."""

    chunk_id: UUID
    paper_id: UUID
    paper_title: str
    authors: list[str]
    publication_year: int | None
    doi: str | None
    page_number: int
    page_end: int | None
    relevance_score: float


@dataclass
class BuiltContext:
    """LLM context and its associated source citations."""

    context: str
    sources: list[SourceCitation]


class ContextBuilder:
    """Build citation-aware context from retrieved chunks."""

    def build(
        self,
        retrieved_chunks: list[RetrievedChunk],
    ) -> BuiltContext:
        """Construct context and source metadata."""

        if not retrieved_chunks:
            return BuiltContext(
                context="",
                sources=[],
            )

        context_parts = []
        sources = []

        for index, retrieved in enumerate(retrieved_chunks, start=1):
            chunk = retrieved.chunk
            paper = chunk.paper

            page_reference = str(chunk.page_number)

            if chunk.page_end is not None and chunk.page_end != chunk.page_number:
                page_reference += f"-{chunk.page_end}"

            context_parts.append(
                f"[Source {index}]\n"
                f"Paper: {paper.title}\n"
                f"Authors: {', '.join(paper.authors)}\n"
                f"Year: {paper.publication_year or 'Unknown'}\n"
                f"Pages: {page_reference}\n"
                f"Content:\n{chunk.text}"
            )

            sources.append(
                SourceCitation(
                    chunk_id=chunk.id,
                    paper_id=paper.id,
                    paper_title=paper.title,
                    authors=paper.authors,
                    publication_year=paper.publication_year,
                    doi=paper.doi,
                    page_number=chunk.page_number,
                    page_end=chunk.page_end,
                    relevance_score=retrieved.score,
                )
            )

        return BuiltContext(
            context="\n\n---\n\n".join(context_parts),
            sources=sources,
        )
