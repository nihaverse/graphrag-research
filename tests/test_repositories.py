import uuid

from src.storage.models import Chunk, Paper
from src.storage.repositories import ChunkRepository, PaperRepository


def create_test_paper():
    return Paper(
        title="Test Research Paper",
        authors=["Author One"],
        abstract="Test abstract",
        publication_year=2025,
        file_path="data/papers/test.pdf",
        file_hash=uuid.uuid4().hex,
        page_count=5,
    )


def test_create_and_get_paper(db_session):
    repository = PaperRepository(db_session)
    paper = repository.create(create_test_paper())

    result = repository.get_by_id(paper.id)

    assert result is not None
    assert result.title == "Test Research Paper"


def test_get_paper_by_file_hash(db_session):
    repository = PaperRepository(db_session)
    paper = create_test_paper()

    repository.create(paper)

    result = repository.get_by_file_hash(paper.file_hash)

    assert result is not None
    assert result.id == paper.id


def test_delete_paper(db_session):
    repository = PaperRepository(db_session)
    paper = repository.create(create_test_paper())

    result = repository.delete(paper.id)

    assert result is True
    assert repository.get_by_id(paper.id) is None


def test_create_chunk(db_session):
    paper_repository = PaperRepository(db_session)
    chunk_repository = ChunkRepository(db_session)

    paper = paper_repository.create(create_test_paper())

    chunk = Chunk(
        paper_id=paper.id,
        chunk_index=0,
        text="This is a test research passage.",
        page_number=1,
        page_end=1,
        token_count=8,
    )

    created_chunk = chunk_repository.create(chunk)

    assert created_chunk.id is not None
    assert created_chunk.paper_id == paper.id


def test_get_chunks_by_paper(db_session):
    paper_repository = PaperRepository(db_session)
    chunk_repository = ChunkRepository(db_session)

    paper = paper_repository.create(create_test_paper())

    chunks = [
        Chunk(
            paper_id=paper.id,
            chunk_index=index,
            text=f"Research passage {index}",
            page_number=index + 1,
            token_count=5,
        )
        for index in range(3)
    ]

    chunk_repository.create_many(chunks)

    result = chunk_repository.get_by_paper(paper.id)

    assert len(result) == 3
    assert [chunk.chunk_index for chunk in result] == [0, 1, 2]


def test_delete_chunks_by_paper(db_session):
    paper_repository = PaperRepository(db_session)
    chunk_repository = ChunkRepository(db_session)

    paper = paper_repository.create(create_test_paper())

    chunk_repository.create(
        Chunk(
            paper_id=paper.id,
            chunk_index=0,
            text="Test passage",
            page_number=1,
            token_count=3,
        )
    )

    deleted_count = chunk_repository.delete_by_paper(paper.id)

    assert deleted_count == 1
    assert chunk_repository.get_by_paper(paper.id) == []


def test_get_chunks_by_ids(db_session):
    paper_repository = PaperRepository(db_session)
    chunk_repository = ChunkRepository(db_session)

    paper = paper_repository.create(create_test_paper())

    chunks = [
        Chunk(
            paper_id=paper.id,
            chunk_index=index,
            text=f"Research passage {index}",
            page_number=index + 1,
            token_count=5,
        )
        for index in range(3)
    ]
    created_chunks = chunk_repository.create_many(chunks)

    result = chunk_repository.get_by_ids([created_chunks[0].id, created_chunks[2].id])

    assert len(result) == 2
    assert {chunk.id for chunk in result} == {
        created_chunks[0].id,
        created_chunks[2].id,
    }
    assert all(chunk.paper is not None for chunk in result)


def test_get_chunks_by_ids_empty_list(db_session):
    repository = ChunkRepository(db_session)

    assert repository.get_by_ids([]) == []
