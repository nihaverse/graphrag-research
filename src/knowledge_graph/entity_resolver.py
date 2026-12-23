from dataclasses import dataclass
from difflib import SequenceMatcher

from src.storage.models import Entity
from src.storage.repositories import EntityAliasRepository


@dataclass(frozen=True)
class EntityMatch:
    entity: Entity
    confidence: float
    match_type: str


@dataclass(frozen=True)
class EntityResolutionResult:
    matches: list[EntityMatch]

    @property
    def is_ambiguous(self) -> bool:
        return len(self.matches) > 1

    @property
    def auto_merge_candidate(self) -> Entity | None:
        if len(self.matches) != 1:
            return None

        match = self.matches[0]

        if match.match_type in {"exact_name", "exact_alias"}:
            return match.entity

        return None


class EntityResolver:
    FUZZY_THRESHOLD = 0.75

    def __init__(
        self,
        alias_repository: EntityAliasRepository,
    ) -> None:
        self.alias_repository = alias_repository

    @staticmethod
    def normalize_name(name: str) -> str:
        return " ".join(name.casefold().split())

    def find_candidates(
        self,
        entity_name: str,
        entity_type: str,
        candidates: list[Entity],
    ) -> EntityResolutionResult:
        normalized_name = self.normalize_name(entity_name)
        normalized_type = entity_type.casefold().strip()

        if not normalized_name:
            return EntityResolutionResult(matches=[])

        compatible_candidates = [
            entity
            for entity in candidates
            if entity.entity_type.casefold().strip() == normalized_type
        ]

        matches: dict[str, EntityMatch] = {}

        # 1. Exact canonical-name matching.
        for entity in compatible_candidates:
            if entity.normalized_name == normalized_name:
                matches[str(entity.id)] = EntityMatch(
                    entity=entity,
                    confidence=1.0,
                    match_type="exact_name",
                )

        # 2. Exact alias matching.
        aliases = self.alias_repository.get_by_normalized_alias(normalized_name)

        compatible_ids = {entity.id for entity in compatible_candidates}

        for alias in aliases:
            if alias.entity_id not in compatible_ids:
                continue

            entity = next(
                item for item in compatible_candidates if item.id == alias.entity_id
            )

            existing = matches.get(str(entity.id))

            if existing is None:
                matches[str(entity.id)] = EntityMatch(
                    entity=entity,
                    confidence=0.98,
                    match_type="exact_alias",
                )

        # 3. Fuzzy matching.
        for entity in compatible_candidates:
            entity_id = str(entity.id)

            if entity_id in matches:
                continue

            similarity = SequenceMatcher(
                None,
                normalized_name,
                self.normalize_name(entity.canonical_name),
            ).ratio()

            if similarity >= self.FUZZY_THRESHOLD:
                matches[entity_id] = EntityMatch(
                    entity=entity,
                    confidence=round(similarity, 4),
                    match_type="fuzzy_name",
                )

        ranked_matches = sorted(
            matches.values(),
            key=lambda match: match.confidence,
            reverse=True,
        )

        return EntityResolutionResult(matches=ranked_matches)
