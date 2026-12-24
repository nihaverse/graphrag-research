import re
from dataclasses import dataclass
from uuid import UUID

from src.knowledge_graph.entity_resolver import EntityMatch, EntityResolver
from src.storage.repositories import (
    EntityAliasRepository,
    EntityRepository,
)


@dataclass(frozen=True)
class QueryEntityResolutionResult:
    """Entities identified and resolved from a user query."""

    matches: list[EntityMatch]

    @property
    def entity_ids(self) -> list[UUID]:
        """Return unique resolved entity IDs."""

        return list(dict.fromkeys(match.entity.id for match in self.matches))


class QueryEntityResolver:
    """Identify existing graph entities mentioned in a user query."""

    def __init__(
        self,
        entity_repository: EntityRepository,
        alias_repository: EntityAliasRepository,
        entity_resolver: EntityResolver,
    ) -> None:
        self.entity_repository = entity_repository
        self.alias_repository = alias_repository
        self.entity_resolver = entity_resolver

    @staticmethod
    def _contains_phrase(query: str, phrase: str) -> bool:
        """Check whether a complete phrase occurs in the query."""

        pattern = rf"(?<!\w){re.escape(phrase)}(?!\w)"
        return re.search(pattern, query) is not None

    def resolve(self, query: str) -> QueryEntityResolutionResult:
        """Find canonical entity names and aliases appearing in a query."""

        if not query or not query.strip():
            return QueryEntityResolutionResult(matches=[])

        normalized_query = self.entity_resolver.normalize_name(query)

        entities = self.entity_repository.get_all()
        aliases = self.alias_repository.get_all()

        # Map searchable names to their corresponding entity types.
        candidate_names: dict[tuple[str, str], None] = {}

        for entity in entities:
            candidate_names[(entity.normalized_name, entity.entity_type)] = None

        entity_by_id = {entity.id: entity for entity in entities}

        for alias in aliases:
            entity = entity_by_id.get(alias.entity_id)

            if entity is not None:
                candidate_names[(alias.normalized_alias, entity.entity_type)] = None

        matches: dict[UUID, EntityMatch] = {}

        for name, entity_type in candidate_names:
            if not name or not self._contains_phrase(normalized_query, name):
                continue

            resolution = self.entity_resolver.find_candidates(
                entity_name=name,
                entity_type=entity_type,
                candidates=entities,
            )

            for match in resolution.matches:
                if match.match_type not in {"exact_name", "exact_alias"}:
                    continue

                existing = matches.get(match.entity.id)

                if existing is None or match.confidence > existing.confidence:
                    matches[match.entity.id] = match

        ranked_matches = sorted(
            matches.values(),
            key=lambda match: (-match.confidence, match.entity.canonical_name),
        )

        return QueryEntityResolutionResult(matches=ranked_matches)
