import networkx as nx

from src.storage.repositories import (
    EntityRepository,
    RelationshipRepository,
)


class GraphBuilder:
    """Build an in-memory NetworkX graph from PostgreSQL data."""

    def __init__(
        self,
        entity_repository: EntityRepository,
        relationship_repository: RelationshipRepository,
    ) -> None:
        self.entity_repository = entity_repository
        self.relationship_repository = relationship_repository

    def build_graph(self) -> nx.MultiDiGraph:
        graph = nx.MultiDiGraph()

        # Add entities as graph nodes.
        entities = self.entity_repository.get_all()

        for entity in entities:
            graph.add_node(
                entity.id,
                canonical_name=entity.canonical_name,
                normalized_name=entity.normalized_name,
                entity_type=entity.entity_type,
                description=entity.description,
                properties=entity.properties_json or {},
            )

        # Add relationships as directed graph edges.
        relationships = self.relationship_repository.get_all()

        for relationship in relationships:
            # Avoid adding edges with missing endpoints.
            if not graph.has_node(relationship.source_entity_id) or not graph.has_node(
                relationship.target_entity_id
            ):
                continue

            graph.add_edge(
                relationship.source_entity_id,
                relationship.target_entity_id,
                key=relationship.id,
                relationship_id=relationship.id,
                relationship_type=relationship.relationship_type,
                description=relationship.description,
                properties=relationship.properties_json or {},
            )

        return graph
