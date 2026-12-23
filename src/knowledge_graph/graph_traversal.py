from dataclasses import dataclass
from typing import Any, Literal
from uuid import UUID

import networkx as nx


@dataclass(frozen=True)
class GraphNeighbor:
    """A neighboring entity connected by one relationship."""

    entity_id: UUID
    direction: Literal["incoming", "outgoing"]
    relationship_id: UUID
    relationship_type: str
    description: str | None
    properties: dict[str, Any]


@dataclass(frozen=True)
class GraphEdge:
    """Relationship metadata for an edge in a discovered path."""

    source_id: UUID
    target_id: UUID
    relationship_id: UUID
    relationship_type: str
    description: str | None
    properties: dict[str, Any]


@dataclass(frozen=True)
class GraphPath:
    """A directed path through the knowledge graph."""

    nodes: tuple[UUID, ...]
    edges: tuple[GraphEdge, ...]

    @property
    def length(self) -> int:
        return len(self.edges)


class GraphTraversalService:
    """Perform bounded traversal over a NetworkX knowledge graph."""

    def get_neighbors(
        self,
        graph: nx.MultiDiGraph,
        entity_id: UUID,
        direction: Literal["incoming", "outgoing", "both"] = "both",
        relationship_types: set[str] | None = None,
    ) -> list[GraphNeighbor]:
        """Return relationships connecting an entity to its neighbors."""
        if not graph.has_node(entity_id):
            return []

        if direction not in {"incoming", "outgoing", "both"}:
            raise ValueError("direction must be incoming, outgoing, or both")

        allowed_types = (
            {relationship_type.casefold() for relationship_type in relationship_types}
            if relationship_types is not None
            else None
        )

        neighbors: list[GraphNeighbor] = []

        if direction in {"outgoing", "both"}:
            for _, target_id, relationship_id, data in graph.out_edges(
                entity_id,
                keys=True,
                data=True,
            ):
                relationship_type = data["relationship_type"]

                if allowed_types is not None and (
                    relationship_type.casefold() not in allowed_types
                ):
                    continue

                neighbors.append(
                    GraphNeighbor(
                        entity_id=target_id,
                        direction="outgoing",
                        relationship_id=relationship_id,
                        relationship_type=relationship_type,
                        description=data.get("description"),
                        properties=data.get("properties", {}),
                    )
                )

        if direction in {"incoming", "both"}:
            for source_id, _, relationship_id, data in graph.in_edges(
                entity_id,
                keys=True,
                data=True,
            ):
                relationship_type = data["relationship_type"]

                if allowed_types is not None and (
                    relationship_type.casefold() not in allowed_types
                ):
                    continue

                neighbors.append(
                    GraphNeighbor(
                        entity_id=source_id,
                        direction="incoming",
                        relationship_id=relationship_id,
                        relationship_type=relationship_type,
                        description=data.get("description"),
                        properties=data.get("properties", {}),
                    )
                )

        return neighbors

    def find_paths(
        self,
        graph: nx.MultiDiGraph,
        source_id: UUID,
        target_id: UUID,
        max_depth: int = 3,
        relationship_types: set[str] | None = None,
        max_paths: int = 100,
    ) -> list[GraphPath]:
        """Find directed, cycle-free paths between two entities."""
        if max_depth < 1:
            raise ValueError("max_depth must be at least 1")

        if max_paths < 1:
            raise ValueError("max_paths must be at least 1")

        if not graph.has_node(source_id) or not graph.has_node(target_id):
            return []

        if source_id == target_id:
            return [GraphPath(nodes=(source_id,), edges=())]

        allowed_types = (
            {relationship_type.casefold() for relationship_type in relationship_types}
            if relationship_types is not None
            else None
        )

        paths: list[GraphPath] = []

        def traverse(
            current_id: UUID,
            visited: set[UUID],
            current_nodes: list[UUID],
            current_edges: list[GraphEdge],
        ) -> None:
            if len(paths) >= max_paths:
                return

            if len(current_edges) >= max_depth:
                return

            outgoing_edges = sorted(
                graph.out_edges(current_id, keys=True, data=True),
                key=lambda edge: str(edge[2]),
            )

            for _, next_id, relationship_id, data in outgoing_edges:
                if next_id in visited:
                    continue

                relationship_type = data["relationship_type"]

                if allowed_types is not None and (
                    relationship_type.casefold() not in allowed_types
                ):
                    continue

                edge = GraphEdge(
                    source_id=current_id,
                    target_id=next_id,
                    relationship_id=relationship_id,
                    relationship_type=relationship_type,
                    description=data.get("description"),
                    properties=data.get("properties", {}),
                )

                next_nodes = [*current_nodes, next_id]
                next_edges = [*current_edges, edge]

                if next_id == target_id:
                    paths.append(
                        GraphPath(
                            nodes=tuple(next_nodes),
                            edges=tuple(next_edges),
                        )
                    )

                    if len(paths) >= max_paths:
                        return

                    continue

                traverse(
                    current_id=next_id,
                    visited=visited | {next_id},
                    current_nodes=next_nodes,
                    current_edges=next_edges,
                )

                if len(paths) >= max_paths:
                    return

        traverse(
            current_id=source_id,
            visited={source_id},
            current_nodes=[source_id],
            current_edges=[],
        )

        return paths
