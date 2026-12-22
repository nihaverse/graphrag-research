import re

from src.rag.context_builder import SourceCitation
from src.rag.exceptions import CitationValidationError


class CitationHandler:
    """Extract and validate source references in generated answers."""

    CITATION_PATTERN = re.compile(r"\[Source\s+(\d+)\]")

    def extract_citations(
        self,
        answer: str,
        sources: list[SourceCitation],
    ) -> list[SourceCitation]:
        """Return unique cited sources in the order they appear."""

        citation_numbers = self.CITATION_PATTERN.findall(answer)

        if not citation_numbers:
            return []

        cited_sources = []
        seen = set()

        for number in citation_numbers:
            source_index = int(number)

            if source_index < 1 or source_index > len(sources):
                raise CitationValidationError(
                    f"Answer contains an unknown citation: [Source {number}]."
                )

            if source_index not in seen:
                cited_sources.append(sources[source_index - 1])
                seen.add(source_index)

        return cited_sources
