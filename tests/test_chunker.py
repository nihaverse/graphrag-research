from src.ingestion.chunker import TextChunker
from src.ingestion.pdf_extractor import ExtractedPage


def test_chunk_pages_creates_chunks():
    pages = [
        ExtractedPage(
            page_number=1,
            text=" ".join(f"word{i}" for i in range(1200)),
        )
    ]

    chunker = TextChunker(chunk_size=500, chunk_overlap=100)
    chunks = chunker.chunk_pages(pages)

    assert len(chunks) == 3
    assert chunks[0].chunk_index == 0
    assert chunks[1].chunk_index == 1
    assert chunks[2].chunk_index == 2


def test_chunk_overlap_is_preserved():
    pages = [
        ExtractedPage(
            page_number=1,
            text=" ".join(f"word{i}" for i in range(600)),
        )
    ]

    chunker = TextChunker(chunk_size=500, chunk_overlap=100)
    chunks = chunker.chunk_pages(pages)

    first_words = chunks[0].text.split()
    second_words = chunks[1].text.split()

    assert first_words[-100:] == second_words[:100]


def test_chunks_preserve_page_numbers():
    pages = [
        ExtractedPage(page_number=1, text="First page research content."),
        ExtractedPage(page_number=2, text="Second page research content."),
    ]

    chunker = TextChunker(chunk_size=500, chunk_overlap=100)
    chunks = chunker.chunk_pages(pages)

    assert len(chunks) == 2
    assert chunks[0].page_number == 1
    assert chunks[1].page_number == 2


def test_chunk_content_hash_is_generated():
    pages = [
        ExtractedPage(page_number=1, text="Research paper content."),
    ]

    chunker = TextChunker()
    chunks = chunker.chunk_pages(pages)

    assert len(chunks[0].content_hash) == 64
    assert chunks[0].token_count > 0
