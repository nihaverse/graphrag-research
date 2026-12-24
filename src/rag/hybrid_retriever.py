from uuid import UUID

from src.knowledge_graph.query_entity_resolver import QueryEntityResolver
from src.rag.graph_retriever import GraphRetriever
from src.rag.retriever import RetrievedChunk, Retriever


class HybridRetriever:
    """Combine vector and graph retrieval using Reciprocal Rank Fusion."""

    RRF_K = 60

    def __init__(
        self,
        vector_retriever: Retriever,
        graph_retriever: GraphRetriever,
        query_entity_resolver: QueryEntityResolver,
        max_graph_depth: int = 2,
    ) -> None:
        if max_graph_depth < 1:
            raise ValueError("max_graph_depth must be at least 1.")

        self.vector_retriever = vector_retriever
        self.graph_retriever = graph_retriever
        self.query_entity_resolver = query_entity_resolver
        self.max_graph_depth = max_graph_depth

    def _fuse_results(
        self,
        vector_results: list[RetrievedChunk],
        graph_results: list[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        """Combine ranked results using Reciprocal Rank Fusion."""

        fused_scores: dict[UUID, float] = {}
        chunks_by_id: dict[UUID, RetrievedChunk] = {}

        retrieval_channels = (vector_results, graph_results)

        for results in retrieval_channels:
            for rank, result in enumerate(results, start=1):
                chunk_id = result.chunk.id

                chunks_by_id[chunk_id] = result

                fused_scores[chunk_id] = fused_scores.get(chunk_id, 0.0) + (
                    1.0 / (self.RRF_K + rank)
                )

        ranked_chunks = sorted(
            fused_scores,
            key=lambda chunk_id: (-fused_scores[chunk_id], str(chunk_id)),
        )

        return [
            RetrievedChunk(
                chunk=chunks_by_id[chunk_id].chunk,
                score=fused_scores[chunk_id],
            )
            for chunk_id in ranked_chunks[:top_k]
        ]

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Retrieve and fuse semantically and graph-relevant chunks."""

        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k < 1:
            raise ValueError("top_k must be positive.")

        # Retrieve semantically relevant chunks.
        vector_results = self.vector_retriever.retrieve(
            query=query,
            top_k=top_k,
        )

        # Identify entities mentioned in the query.
        resolution = self.query_entity_resolver.resolve(query)

        # Retrieve graph-connected evidence when entities are identified.
        graph_results = []

        if resolution.entity_ids:
            graph_results = self.graph_retriever.retrieve(
                entity_ids=resolution.entity_ids,
                max_depth=self.max_graph_depth,
            )

        # Fuse both retrieval channels.
        return self._fuse_results(
            vector_results=vector_results,
            graph_results=graph_results,
            top_k=top_k,
        )
