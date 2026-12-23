import json
import logging
import re
import uuid

from src.knowledge_graph.exceptions import (
    EntityExtractionResponseError,
)
from src.knowledge_graph.schemas import EntityExtractionResult
from src.llm.base import LLMProvider
from src.storage.models import Entity, EntityMention
from src.storage.repositories import (
    EntityMentionRepository,
    EntityRepository,
)

logger = logging.getLogger(__name__)


SYSTEM_INSTRUCTION = """
You are an expert research-paper entity extraction system.

Extract meaningful research entities from the supplied text.

Entity categories may include:
- method
- model
- dataset
- metric
- concept
- task
- algorithm
- tool
- organization

Rules:
1. Extract entities explicitly mentioned in the text.
2. Do not invent entities or infer unsupported information.
3. Preserve the exact surface form as it appears in the text.
4. Provide a concise canonical name.
5. Provide a short description only when supported by the text.
6. Confidence must be between 0 and 1.
7. Do not extract generic words without research significance.
8. Return only valid JSON matching the requested schema.

Expected JSON structure:
{
    "entities": [
        {
            "entity_name": "Graph Neural Network",
            "entity_type": "method",
            "surface_form": "graph neural networks",
            "description": "Neural networks operating on graph structures",
            "confidence": 0.95
        }
    ]
}

If no meaningful entities are found, return:
{"entities": []}
"""


class EntityExtractor:
    """Extract entities from research-paper chunks."""

    def __init__(
        self,
        llm_provider: LLMProvider,
        entity_repository: EntityRepository,
        mention_repository: EntityMentionRepository,
    ):
        self.llm_provider = llm_provider
        self.entity_repository = entity_repository
        self.mention_repository = mention_repository

    @staticmethod
    def _normalize_name(name: str) -> str:
        """Normalize an entity name for database lookup."""

        return " ".join(name.casefold().split())

    @staticmethod
    def _parse_response(response: str) -> EntityExtractionResult:
        """Parse and validate the LLM JSON response."""

        cleaned_response = response.strip()

        if cleaned_response.startswith("```"):
            cleaned_response = re.sub(
                r"^```(?:json)?\s*",
                "",
                cleaned_response,
                flags=re.IGNORECASE,
            )
            cleaned_response = re.sub(r"\s*```$", "", cleaned_response)

        try:
            parsed_response = json.loads(cleaned_response)
            return EntityExtractionResult.model_validate(parsed_response)

        except (json.JSONDecodeError, ValueError) as exc:
            raise EntityExtractionResponseError(
                "LLM returned an invalid entity extraction response."
            ) from exc

    @staticmethod
    def _find_occurrences(
        text: str,
        surface_form: str,
    ) -> list[tuple[int, int]]:
        """Find all case-insensitive occurrences in the original chunk."""

        return [
            match.span()
            for match in re.finditer(
                re.escape(surface_form),
                text,
                flags=re.IGNORECASE,
            )
        ]

    def extract_from_chunk(
        self,
        chunk_id: uuid.UUID,
        chunk_text: str,
    ) -> list[Entity]:
        """Extract entities and persist their mentions for one chunk."""

        if not chunk_text.strip():
            raise ValueError("Chunk text cannot be empty.")

        prompt = (
            "Extract research entities from the following paper passage.\n\n"
            f"PASSAGE:\n{chunk_text}"
        )

        response = self.llm_provider.generate(
            prompt=prompt,
            system_instruction=SYSTEM_INSTRUCTION,
        )

        extraction_result = self._parse_response(response)
        extracted_entities = []

        for extracted in extraction_result.entities:
            normalized_name = self._normalize_name(extracted.entity_name)
            normalized_type = extracted.entity_type.casefold().strip()

            if not self._find_occurrences(chunk_text, extracted.surface_form):
                logger.warning(
                    "Surface form %r not found in chunk %s.",
                    extracted.surface_form,
                    chunk_id,
                )
                continue

            entity = self.entity_repository.get_by_normalized_name(
                normalized_name,
                normalized_type,
            )

            if entity is None:
                entity = self.entity_repository.create(
                    Entity(
                        canonical_name=extracted.entity_name,
                        normalized_name=normalized_name,
                        entity_type=normalized_type,
                        description=extracted.description,
                    )
                )

            occurrences = self._find_occurrences(
                chunk_text,
                extracted.surface_form,
            )

            existing_mentions = self.mention_repository.get_by_entity(entity.id)

            existing_offsets = {
                (mention.chunk_id, mention.start_offset, mention.end_offset)
                for mention in existing_mentions
            }

            for start_offset, end_offset in occurrences:
                mention_key = (chunk_id, start_offset, end_offset)

                if mention_key in existing_offsets:
                    continue

                self.mention_repository.create(
                    EntityMention(
                        entity_id=entity.id,
                        chunk_id=chunk_id,
                        surface_form=extracted.surface_form,
                        start_offset=start_offset,
                        end_offset=end_offset,
                        confidence=extracted.confidence,
                    )
                )

            extracted_entities.append(entity)

        return extracted_entities
