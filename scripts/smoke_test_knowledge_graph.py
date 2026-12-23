import argparse
import logging
import sys

logger = logging.getLogger(__name__)

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_settings
from src.ingestion.ingestion_service import IngestionService
from src.knowledge_graph.entity_extractor import EntityExtractor
from src.knowledge_graph.entity_merge_service import EntityMergeService
from src.knowledge_graph.entity_resolver import EntityResolver
from src.knowledge_graph.graph_builder import GraphBuilder
from src.knowledge_graph.pipeline import KnowledgeGraphPipeline
from src.knowledge_graph.relationship_extractor import RelationshipExtractor
from src.llm.gemini_provider import GeminiLLMProvider
from src.storage.database import check_database_connection, get_db_session
from src.storage.repositories import (
    ChunkRepository,
    EntityAliasRepository,
    EntityMentionRepository,
    EntityRepository,
    RelationshipEvidenceRepository,
    RelationshipRepository,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s",
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run an end-to-end Knowledge Graph integration test."
    )
    parser.add_argument(
        "pdf",
        type=Path,
        help="Path to a research-paper PDF.",
    )
    parser.add_argument(
        "--max-chunks",
        type=int,
        default=3,
        help="Maximum number of chunks to process (default: 3).",
    )

    args = parser.parse_args()

    if args.max_chunks <= 0:
        parser.error("--max-chunks must be greater than zero.")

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

    print("\n[2/5] Initializing Gemini LLM provider...")

    llm_provider = GeminiLLMProvider()

    print("LLM provider initialized.")

    try:
        with get_db_session() as session:
            print("\n[3/5] Ingesting research paper...")

            ingestion_service = IngestionService(session)
            paper = ingestion_service.ingest_pdf(pdf_path)

            print(f"Paper: {paper.title}")
            print(f"Paper ID: {paper.id}")

            entity_repository = EntityRepository(session)
            alias_repository = EntityAliasRepository(session)
            mention_repository = EntityMentionRepository(session)
            relationship_repository = RelationshipRepository(session)
            evidence_repository = RelationshipEvidenceRepository(session)
            chunk_repository = ChunkRepository(session)

            entity_extractor = EntityExtractor(
                llm_provider=llm_provider,
                entity_repository=entity_repository,
                mention_repository=mention_repository,
            )

            relationship_extractor = RelationshipExtractor(
                llm_provider=llm_provider,
                entity_repository=entity_repository,
                mention_repository=mention_repository,
                relationship_repository=relationship_repository,
                evidence_repository=evidence_repository,
            )

            entity_resolver = EntityResolver(
                alias_repository=alias_repository,
            )

            merge_service = EntityMergeService(
                session=session,
                entity_repository=entity_repository,
                alias_repository=alias_repository,
                mention_repository=mention_repository,
                relationship_repository=relationship_repository,
                evidence_repository=evidence_repository,
            )

            graph_builder = GraphBuilder(
                entity_repository=entity_repository,
                relationship_repository=relationship_repository,
            )

            pipeline = KnowledgeGraphPipeline(
                session=session,
                chunk_repository=chunk_repository,
                entity_repository=entity_repository,
                alias_repository=alias_repository,
                mention_repository=mention_repository,
                entity_extractor=entity_extractor,
                relationship_extractor=relationship_extractor,
                entity_resolver=entity_resolver,
                entity_merge_service=merge_service,
                graph_builder=graph_builder,
            )

            print("\n[4/5] Running knowledge graph pipeline...")
            print(f"Maximum chunks: {args.max_chunks}")

            result = pipeline.process_paper(
                paper_id=paper.id,
                max_chunks=args.max_chunks,
            )

            # Persist all successful extraction and resolution changes.
            session.commit()

            print("\n[5/5] Verifying graph and provenance...")

            relationships = relationship_repository.get_all()

            evidence_count = sum(
                len(evidence_repository.get_by_relationship(rel.id))
                for rel in relationships
            )

            mention_count = sum(
                len(mention_repository.get_by_entity(entity.id))
                for entity in entity_repository.get_all()
            )

            print("\n" + "=" * 65)
            print("KNOWLEDGE GRAPH SMOKE TEST RESULTS")
            print("=" * 65)

            print(f"Paper: {paper.title}")
            print(f"Paper ID: {result.paper_id}")
            print(f"Chunks processed: {result.processed_chunks}")
            print(f"Extracted entities: {result.extracted_entities}")
            print(f"Extracted relationships: {result.extracted_relationships}")
            print(f"Created aliases: {result.created_aliases}")
            print(f"Merged entities: {result.merged_entities}")
            print(f"Ambiguous entities: {result.ambiguous_entities}")
            print(f"Fuzzy candidates: {result.fuzzy_candidates}")

            print("\nPersisted graph statistics:")
            print(f"Graph nodes: {result.graph.number_of_nodes()}")
            print(f"Graph edges: {result.graph.number_of_edges()}")
            print(f"Total entity mentions: {mention_count}")
            print(f"Total relationships: {len(relationships)}")
            print(f"Total relationship evidence records: {evidence_count}")

            print("\nSample entities:")

            for _, data in list(result.graph.nodes(data=True))[:10]:
                print(f"- {data.get('canonical_name')} ({data.get('entity_type')})")

            print("\nSample relationships:")

            for source, target, data in list(result.graph.edges(data=True))[:10]:
                print(
                    f"- {result.graph.nodes[source].get('canonical_name')} "
                    f"--[{data.get('relationship_type')}]--> "
                    f"{result.graph.nodes[target].get('canonical_name')}"
                )

            print("=" * 65)

    except Exception:
        logger.exception("Knowledge graph smoke test failed.")
        return 1

    print("\nKnowledge graph integration test completed successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
