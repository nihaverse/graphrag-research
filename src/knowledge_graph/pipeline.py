from dataclasses import dataclass
from uuid import UUID

import networkx as nx
from sqlalchemy.orm import Session

from src.knowledge_graph.entity_extractor import EntityExtractor
from src.knowledge_graph.entity_merge_service import EntityMergeService
from src.knowledge_graph.entity_resolver import EntityResolver
from src.knowledge_graph.graph_builder import GraphBuilder
from src.knowledge_graph.relationship_extractor import RelationshipExtractor
from src.storage.models import Entity, EntityAlias
from src.storage.repositories import (
    ChunkRepository,
    EntityAliasRepository,
    EntityMentionRepository,
    EntityRepository,
)


@dataclass(frozen=True)
class KnowledgeGraphPipelineResult:
    paper_id: UUID
    processed_chunks: int
    extracted_entities: int
    extracted_relationships: int
    created_aliases: int
    merged_entities: int
    ambiguous_entities: int
    fuzzy_candidates: int
    graph: nx.MultiDiGraph


class KnowledgeGraphPipeline:
    """Coordinate extraction, resolution, merging, and graph construction."""

    def __init__(
        self,
        session: Session,
        chunk_repository: ChunkRepository,
        entity_repository: EntityRepository,
        alias_repository: EntityAliasRepository,
        mention_repository: EntityMentionRepository,
        entity_extractor: EntityExtractor,
        relationship_extractor: RelationshipExtractor,
        entity_resolver: EntityResolver,
        entity_merge_service: EntityMergeService,
        graph_builder: GraphBuilder,
    ) -> None:
        self.session = session
        self.chunk_repository = chunk_repository
        self.entity_repository = entity_repository
        self.alias_repository = alias_repository
        self.mention_repository = mention_repository
        self.entity_extractor = entity_extractor
        self.relationship_extractor = relationship_extractor
        self.entity_resolver = entity_resolver
        self.entity_merge_service = entity_merge_service
        self.graph_builder = graph_builder

    @staticmethod
    def _normalize_name(name: str) -> str:
        return " ".join(name.casefold().split())

    def _register_surface_form_aliases(
        self,
        entities: list[Entity],
    ) -> int:
        """Register non-canonical mention forms as entity aliases."""
        created_aliases = 0

        for entity in entities:
            canonical_name = self._normalize_name(entity.canonical_name)

            existing_aliases = {
                alias.normalized_alias
                for alias in self.alias_repository.get_by_entity(entity.id)
            }

            mentions = self.mention_repository.get_by_entity(entity.id)

            for mention in mentions:
                normalized_alias = self._normalize_name(mention.surface_form)

                if (
                    not normalized_alias
                    or normalized_alias == canonical_name
                    or normalized_alias in existing_aliases
                ):
                    continue

                self.alias_repository.create(
                    EntityAlias(
                        entity_id=entity.id,
                        alias=mention.surface_form,
                        normalized_alias=normalized_alias,
                    )
                )

                existing_aliases.add(normalized_alias)
                created_aliases += 1

        return created_aliases

    def _resolve_entities(
        self,
        entity_ids: set[UUID],
    ) -> tuple[int, int, int]:
        """Merge safe exact matches and count unresolved candidates."""
        merged_entities = 0
        ambiguous_entities = 0
        fuzzy_candidates = 0

        entities = [
            entity
            for entity_id in entity_ids
            if (entity := self.entity_repository.get_by_id(entity_id)) is not None
        ]

        for entity in entities:
            # An earlier merge may already have deleted this entity.
            current_entity = self.entity_repository.get_by_id(entity.id)

            if current_entity is None:
                continue

            candidates = [
                candidate
                for candidate in self.entity_repository.get_all()
                if candidate.id != current_entity.id
            ]

            result = self.entity_resolver.find_candidates(
                entity_name=current_entity.canonical_name,
                entity_type=current_entity.entity_type,
                candidates=candidates,
            )

            fuzzy_candidates += sum(
                match.match_type == "fuzzy_name" for match in result.matches
            )

            exact_matches = [
                match
                for match in result.matches
                if match.match_type in {"exact_name", "exact_alias"}
            ]

            if len(exact_matches) > 1:
                ambiguous_entities += 1
                continue

            if not exact_matches:
                continue

            survivor = exact_matches[0].entity

            # Preserve the duplicate's canonical name as an alias.
            normalized_name = self._normalize_name(current_entity.canonical_name)

            existing_alias = self.alias_repository.get_by_entity_and_normalized_alias(
                current_entity.id,
                normalized_name,
            )

            if existing_alias is None:
                self.alias_repository.create(
                    EntityAlias(
                        entity_id=current_entity.id,
                        alias=current_entity.canonical_name,
                        normalized_alias=normalized_name,
                    )
                )

            self.entity_merge_service.merge(
                survivor_id=survivor.id,
                duplicate_id=current_entity.id,
            )

            merged_entities += 1

        return merged_entities, ambiguous_entities, fuzzy_candidates

    def process_paper(
        self,
        paper_id: UUID,
        max_chunks: int | None = None,
    ) -> KnowledgeGraphPipelineResult:
        """Process a paper and construct the resulting knowledge graph."""

        if max_chunks is not None and max_chunks <= 0:
            raise ValueError("max_chunks must be greater than zero.")

        chunks = self.chunk_repository.get_by_paper(paper_id)

        if max_chunks is not None:
            chunks = chunks[:max_chunks]

        extracted_entity_ids: set[UUID] = set()
        extracted_relationship_ids: set[UUID] = set()

        for chunk in chunks:
            entities = self.entity_extractor.extract_from_chunk(
                chunk_id=chunk.id,
                chunk_text=chunk.text,
            )

            extracted_entity_ids.update(entity.id for entity in entities)

            relationships = self.relationship_extractor.extract_from_chunk(
                chunk_id=chunk.id,
                chunk_text=chunk.text,
            )

            extracted_relationship_ids.update(
                relationship.id for relationship in relationships
            )

        paper_entities = [
            entity
            for entity_id in extracted_entity_ids
            if (entity := self.entity_repository.get_by_id(entity_id)) is not None
        ]

        created_aliases = self._register_surface_form_aliases(paper_entities)

        merged_entities, ambiguous_entities, fuzzy_candidates = self._resolve_entities(
            extracted_entity_ids
        )

        graph = self.graph_builder.build_graph()

        return KnowledgeGraphPipelineResult(
            paper_id=paper_id,
            processed_chunks=len(chunks),
            extracted_entities=len(extracted_entity_ids),
            extracted_relationships=len(extracted_relationship_ids),
            created_aliases=created_aliases,
            merged_entities=merged_entities,
            ambiguous_entities=ambiguous_entities,
            fuzzy_candidates=fuzzy_candidates,
            graph=graph,
        )
