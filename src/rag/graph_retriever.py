from collections import deque
from dataclasses import dataclass
from uuid import UUID

from src.knowledge_graph.graph_builder import GraphBuilder
from src.knowledge_graph.graph_traversal import GraphTraversalService
from src.rag.retriever import RetrievedChunk
from src.storage.repositories.chunk_repository import ChunkRepository
from src.storage.repositories.entity_mention_repository import (
    EntityMentionRepository,
)
from src.storage.repositories.relationship_evidence_repository import (
    RelationshipEvidenceRepository,
)


@dataclass
class GraphRetrievalCandidates:
    """Entity and relationship candidates discovered through graph traversal."""

    entity_distances: dict[UUID, int]
    relationship_distances: dict[UUID, int]


class GraphRetriever:
    """Retrieve research-paper evidence through knowledge graph traversal."""

    ENTITY_MENTION_WEIGHT = 1.0
    RELATIONSHIP_EVIDENCE_WEIGHT = 1.5

    def __init__(
        self,
        graph_builder: GraphBuilder,
        graph_traversal: GraphTraversalService,
        entity_mention_repository: EntityMentionRepository,
        relationship_evidence_repository: RelationshipEvidenceRepository,
        chunk_repository: ChunkRepository,
    ) -> None:
        self.graph_builder = graph_builder
        self.graph_traversal = graph_traversal
        self.entity_mention_repository = entity_mention_repository
        self.relationship_evidence_repository = relationship_evidence_repository
        self.chunk_repository = chunk_repository

    def _collect_candidates(
        self,
        entity_ids: list[UUID],
        max_depth: int = 2,
    ) -> GraphRetrievalCandidates:
        """Collect reachable entities and relationships using bounded BFS."""

        if max_depth < 1:
            raise ValueError("max_depth must be at least 1.")

        if not entity_ids:
            return GraphRetrievalCandidates({}, {})

        graph = self.graph_builder.build_graph()

        entity_distances: dict[UUID, int] = {}
        relationship_distances: dict[UUID, int] = {}

        queue = deque()

        for entity_id in entity_ids:
            if graph.has_node(entity_id) and entity_id not in entity_distances:
                entity_distances[entity_id] = 0
                queue.append(entity_id)

        while queue:
            current_id = queue.popleft()
            current_depth = entity_distances[current_id]

            if current_depth >= max_depth:
                continue

            neighbors = self.graph_traversal.get_neighbors(
                graph=graph,
                entity_id=current_id,
                direction="both",
            )

            for neighbor in neighbors:
                next_depth = current_depth + 1

                existing_relationship_depth = relationship_distances.get(
                    neighbor.relationship_id
                )

                if (
                    existing_relationship_depth is None
                    or next_depth < existing_relationship_depth
                ):
                    relationship_distances[neighbor.relationship_id] = next_depth

                existing_entity_depth = entity_distances.get(neighbor.entity_id)

                if existing_entity_depth is None or next_depth < existing_entity_depth:
                    entity_distances[neighbor.entity_id] = next_depth
                    queue.append(neighbor.entity_id)

        return GraphRetrievalCandidates(
            entity_distances=entity_distances,
            relationship_distances=relationship_distances,
        )

    @staticmethod
    def _update_score(
        scores: dict[UUID, float],
        chunk_id: UUID,
        score: float,
    ) -> None:
        """Keep the highest score when a chunk is discovered multiple times."""

        scores[chunk_id] = max(scores.get(chunk_id, 0.0), score)

    def retrieve(
        self,
        entity_ids: list[UUID],
        max_depth: int = 2,
    ) -> list[RetrievedChunk]:
        """Retrieve original chunks supporting discovered graph entities."""

        candidates = self._collect_candidates(
            entity_ids=entity_ids,
            max_depth=max_depth,
        )

        chunk_scores: dict[UUID, float] = {}

        # Retrieve chunks containing discovered entities.
        for entity_id, distance in candidates.entity_distances.items():
            mentions = self.entity_mention_repository.get_by_entity(entity_id)

            score = self.ENTITY_MENTION_WEIGHT / (distance + 1)

            for mention in mentions:
                self._update_score(
                    scores=chunk_scores,
                    chunk_id=mention.chunk_id,
                    score=score,
                )

        # Retrieve chunks supporting discovered relationships.
        for relationship_id, distance in candidates.relationship_distances.items():
            evidence_records = (
                self.relationship_evidence_repository.get_by_relationship(
                    relationship_id
                )
            )

            score = self.RELATIONSHIP_EVIDENCE_WEIGHT / distance

            for evidence in evidence_records:
                self._update_score(
                    scores=chunk_scores,
                    chunk_id=evidence.chunk_id,
                    score=score,
                )

        if not chunk_scores:
            return []

        chunks = self.chunk_repository.get_by_ids(list(chunk_scores))

        retrieved_chunks = [
            RetrievedChunk(
                chunk=chunk,
                score=chunk_scores[chunk.id],
            )
            for chunk in chunks
        ]

        return sorted(
            retrieved_chunks,
            key=lambda item: (-item.score, str(item.chunk.id)),
        )
