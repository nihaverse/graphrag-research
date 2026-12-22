import re

from src.rag.context_builder import SourceCitation
from src.rag.exceptions import CitationValidationError


class CitationHandler:
    """Extract and validate source references in generated answers."""

    CITATION_PATTERN = re.compile(
        r"\[Source\s+(\d+(?:(?:\s*,\s*(?:Source\s+)?)\d+)*)\]",
        re.IGNORECASE,
    )

    def extract_citations(
        self,
        answer: str,
        sources: list[SourceCitation],
    ) -> list[SourceCitation]:
        """Return unique cited sources in the order they appear."""

        citation_groups = self.CITATION_PATTERN.findall(answer)

        if not citation_groups:
            return []

        cited_sources = []
        seen = set()

        for group in citation_groups:
            numbers = re.findall(r"\d+", group)

            for number in numbers:
                source_index = int(number)

                if source_index < 1 or source_index > len(sources):
                    raise CitationValidationError(
                        f"Answer contains an unknown citation: [Source {number}]."
                    )

                if source_index not in seen:
                    cited_sources.append(sources[source_index - 1])
                    seen.add(source_index)

        return cited_sources
