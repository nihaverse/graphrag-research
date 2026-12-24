import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_settings
from src.embeddings.gemini_provider import GeminiEmbeddingProvider
from src.ingestion.ingestion_service import IngestionService
from src.knowledge_graph.entity_resolver import EntityResolver
from src.knowledge_graph.graph_builder import GraphBuilder
from src.knowledge_graph.graph_traversal import GraphTraversalService
from src.knowledge_graph.query_entity_resolver import QueryEntityResolver
from src.llm.gemini_provider import GeminiLLMProvider
from src.rag.answer_generator import AnswerGenerator
from src.rag.context_builder import ContextBuilder
from src.rag.graph_retriever import GraphRetriever
from src.rag.hybrid_retriever import HybridRetriever
from src.rag.retriever import Retriever
from src.storage.database import check_database_connection, get_db_session
from src.storage.repositories import (
    ChunkRepository,
    EntityAliasRepository,
    EntityMentionRepository,
    EntityRepository,
    RelationshipEvidenceRepository,
    RelationshipRepository,
)
from src.vector_store.faiss_store import FAISSVectorStore
from src.vector_store.indexing_service import VectorIndexingService

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s",
)

logger = logging.getLogger(__name__)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run an end-to-end Hybrid RAG integration test."
    )
    parser.add_argument(
        "pdf",
        type=Path,
        help="Path to an already ingested research-paper PDF.",
    )
    parser.add_argument(
        "--question",
        default="How does GraphRAG improve traditional retrieval-augmented generation?",
        help="Question to ask about the research papers.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of final retrieved chunks.",
    )
    parser.add_argument(
        "--graph-depth",
        type=int,
        default=2,
        help="Maximum knowledge graph traversal depth.",
    )

    args = parser.parse_args()

    if args.top_k <= 0:
        parser.error("--top-k must be greater than zero.")

    if args.graph_depth <= 0:
        parser.error("--graph-depth must be greater than zero.")

    pdf_path = args.pdf.expanduser().resolve()

    if not pdf_path.is_file():
        print(f"PDF not found: {pdf_path}")
        return 1

    settings = get_settings()
    settings.create_storage_directories()

    print("\n[1/5] Checking PostgreSQL connection...")

    if not check_database_connection():
        print("PostgreSQL connection failed.")
        return 1

    print("PostgreSQL connection successful.")

    try:
        print("\n[2/5] Initializing embedding and vector services...")

        embedding_provider = GeminiEmbeddingProvider()

        vector_store = FAISSVectorStore(
            index_dir=settings.faiss_index_dir,
            dimensions=settings.embedding_dimensions,
        )

        indexing_service = VectorIndexingService(
            embedding_provider=embedding_provider,
            vector_store=vector_store,
        )

        print(f"Embedding model: {embedding_provider.model_name}")
        print(f"Existing FAISS vectors: {vector_store.total_vectors}")

        with get_db_session() as session:
            print("\n[3/5] Loading research paper and indexing chunks...")

            ingestion_service = IngestionService(session)
            paper = ingestion_service.ingest_pdf(pdf_path)

            chunk_repository = ChunkRepository(session)
            chunks = chunk_repository.get_by_paper(paper.id)

            if not chunks:
                print("No chunks found for this paper.")
                return 1

            print(f"Paper: {paper.title}")
            print(f"Paper ID: {paper.id}")
            print(f"Chunks found: {len(chunks)}")

            indexed_count = indexing_service.index_chunks(chunks)

            print(f"Chunks indexed: {indexed_count}")
            print(f"Total FAISS vectors: {vector_store.total_vectors}")

            print("\n[4/5] Initializing hybrid retrieval services...")

            entity_repository = EntityRepository(session)
            alias_repository = EntityAliasRepository(session)
            mention_repository = EntityMentionRepository(session)
            relationship_repository = RelationshipRepository(session)
            evidence_repository = RelationshipEvidenceRepository(session)

            entity_resolver = EntityResolver(
                alias_repository=alias_repository,
            )

            query_entity_resolver = QueryEntityResolver(
                entity_repository=entity_repository,
                alias_repository=alias_repository,
                entity_resolver=entity_resolver,
            )

            graph_builder = GraphBuilder(
                entity_repository=entity_repository,
                relationship_repository=relationship_repository,
            )

            graph_traversal = GraphTraversalService()

            graph_retriever = GraphRetriever(
                graph_builder=graph_builder,
                graph_traversal=graph_traversal,
                entity_mention_repository=mention_repository,
                relationship_evidence_repository=evidence_repository,
                chunk_repository=chunk_repository,
            )

            vector_retriever = Retriever(
                indexing_service=indexing_service,
                chunk_repository=chunk_repository,
            )

            hybrid_retriever = HybridRetriever(
                vector_retriever=vector_retriever,
                graph_retriever=graph_retriever,
                query_entity_resolver=query_entity_resolver,
                max_graph_depth=args.graph_depth,
            )

            graph = graph_builder.build_graph()

            print(f"Graph nodes: {graph.number_of_nodes()}")
            print(f"Graph edges: {graph.number_of_edges()}")

            # Run hybrid retrieval exactly once to avoid duplicate
            # embedding API calls during answer generation.
            resolution = query_entity_resolver.resolve(args.question)

            print(f"Query entities identified: {len(resolution.entity_ids)}")

            answer_generator = AnswerGenerator(
                retriever=hybrid_retriever,
                context_builder=ContextBuilder(),
                llm_provider=GeminiLLMProvider(),
            )

            result = answer_generator.answer(
                question=args.question,
                top_k=args.top_k,
            )

            print(f"Hybrid chunks retrieved: {len(result.sources)}")

            print("\n[5/5] Hybrid RAG results")

            print("\n" + "=" * 70)
            print("HYBRID RAG SMOKE TEST")
            print("=" * 70)

            print("\nQUESTION")
            print(args.question)

            print("\nANSWER")
            print(result.answer)

            print("\nRETRIEVED SOURCES")

            for source in result.sources:
                print(
                    f"- {source.paper_title} | "
                    f"Pages {source.page_number}-{source.page_end} | "
                    f"Score {source.relevance_score:.6f} | "
                    f"Chunk {source.chunk_id}"
                )

            print("\nCITED SOURCES")

            if result.cited_sources:
                for source in result.cited_sources:
                    print(
                        f"- {source.paper_title} | "
                        f"DOI: {source.doi or 'Not available'} | "
                        f"Pages {source.page_number}-{source.page_end} | "
                        f"Chunk {source.chunk_id}"
                    )
            else:
                print(
                    "WARNING: The generated answer contains no valid source citations."
                )

            print("\nGRAPH STATISTICS")
            print(f"Entities in query: {len(resolution.entity_ids)}")
            print(f"Graph nodes: {graph.number_of_nodes()}")
            print(f"Graph edges: {graph.number_of_edges()}")

            print("=" * 70)

    except Exception:
        logger.exception("Hybrid RAG smoke test failed.")
        return 1

    print("\nHybrid RAG integration test completed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
