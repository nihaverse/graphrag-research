import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_settings
from src.embeddings.gemini_provider import GeminiEmbeddingProvider
from src.ingestion.ingestion_service import IngestionService
from src.llm.gemini_provider import GeminiLLMProvider
from src.rag.answer_generator import AnswerGenerator
from src.rag.context_builder import ContextBuilder
from src.rag.retriever import Retriever
from src.storage.database import check_database_connection, get_db_session
from src.storage.repositories.chunk_repository import ChunkRepository
from src.vector_store.faiss_store import FAISSVectorStore
from src.vector_store.indexing_service import VectorIndexingService

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s",
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run an end-to-end Normal RAG integration test."
    )
    parser.add_argument("pdf", type=Path, help="Path to a research-paper PDF.")
    parser.add_argument(
        "--question",
        default="What is the main contribution of this research paper?",
        help="Question to ask about the indexed paper.",
    )
    args = parser.parse_args()

    pdf_path = args.pdf.expanduser().resolve()

    if not pdf_path.is_file():
        print(f"PDF not found: {pdf_path}")
        return 1

    settings = get_settings()
    settings.create_storage_directories()

    print("\n[1/6] Checking PostgreSQL connection...")
    if not check_database_connection():
        print("PostgreSQL connection failed.")
        return 1
    print("PostgreSQL connection successful.")

    print("\n[2/6] Initializing embedding and vector services...")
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
        print("\n[3/6] Ingesting research paper...")
        ingestion_service = IngestionService(session)
        paper = ingestion_service.ingest_pdf(pdf_path)

        print(f"Paper: {paper.title}")
        print(f"Paper ID: {paper.id}")

        chunk_repository = ChunkRepository(session)
        chunks = chunk_repository.get_by_paper(paper.id)

        if not chunks:
            print("No text chunks were extracted from the PDF.")
            return 1

        print(f"Chunks found: {len(chunks)}")

        print("\n[4/6] Generating embeddings and indexing chunks...")
        indexed_count = indexing_service.index_chunks(chunks)

        print(f"Chunks indexed: {indexed_count}")
        print(f"Total FAISS vectors: {vector_store.total_vectors}")

        print("\n[5/6] Verifying FAISS persistence...")
        reloaded_store = FAISSVectorStore(
            index_dir=settings.faiss_index_dir,
            dimensions=settings.embedding_dimensions,
        )

        print(f"Vectors after reload: {reloaded_store.total_vectors}")

        if reloaded_store.total_vectors != vector_store.total_vectors:
            print("FAISS persistence verification failed.")
            return 1

        print("FAISS persistence verified.")

        print("\n[6/6] Running Normal RAG question answering...")
        retriever = Retriever(
            indexing_service=indexing_service,
            chunk_repository=chunk_repository,
        )

        answer_generator = AnswerGenerator(
            retriever=retriever,
            context_builder=ContextBuilder(),
            llm_provider=GeminiLLMProvider(),
        )

        result = answer_generator.answer(
            question=args.question,
            top_k=5,
        )

        print("\n" + "=" * 70)
        print("QUESTION")
        print(args.question)

        print("\nANSWER")
        print(result.answer)

        print("\nCITED SOURCES")
        if result.cited_sources:
            for source in result.cited_sources:
                print(
                    f"- {source.paper_title} | "
                    f"Pages {source.page_number}-{source.page_end} | "
                    f"Chunk {source.chunk_id}"
                )
        else:
            print("WARNING: The generated answer contains no valid source citations.")

        print("=" * 70)

    print("\nIntegration test completed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
