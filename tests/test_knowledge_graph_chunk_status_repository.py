from src.storage.models import (
    Chunk,
    Paper,
)
from src.storage.repositories import (
    ChunkRepository,
    KnowledgeGraphChunkStatusRepository,
    PaperRepository,
)


def create_test_paper():
    return Paper(
        title="Test Research Paper",
        authors=["Test Author"],
        file_path="test.pdf",
        file_hash="a" * 64,
        page_count=2,
    )


def create_test_chunk(paper_id, chunk_index=0):
    return Chunk(
        paper_id=paper_id,
        chunk_index=chunk_index,
        text=f"Test chunk {chunk_index}",
        page_number=1,
        token_count=10,
        content_hash=f"hash-{chunk_index}",
    )


def test_create_and_get_status(db_session):
    paper_repository = PaperRepository(db_session)
    chunk_repository = ChunkRepository(db_session)
    status_repository = KnowledgeGraphChunkStatusRepository(db_session)

    paper = paper_repository.create(create_test_paper())
    chunk = chunk_repository.create(create_test_chunk(paper.id))

    status = status_repository.get_or_create(chunk.id)

    result = status_repository.get_by_chunk_id(chunk.id)

    assert result is not None
    assert result.id == status.id
    assert result.entity_status == "pending"
    assert result.relationship_status == "pending"
    assert result.entity_attempts == 0
    assert result.relationship_attempts == 0


def test_get_for_paper(db_session):
    paper_repository = PaperRepository(db_session)
    chunk_repository = ChunkRepository(db_session)
    status_repository = KnowledgeGraphChunkStatusRepository(db_session)

    paper = paper_repository.create(create_test_paper())

    first_chunk = chunk_repository.create(create_test_chunk(paper.id, 0))
    second_chunk = chunk_repository.create(create_test_chunk(paper.id, 1))

    first_status = status_repository.get_or_create(first_chunk.id)
    second_status = status_repository.get_or_create(second_chunk.id)

    result = status_repository.get_for_paper(paper.id)

    assert [item.id for item in result] == [
        first_status.id,
        second_status.id,
    ]


def test_begin_entity_attempt_increments_only_entity_attempts(db_session):
    paper_repository = PaperRepository(db_session)
    chunk_repository = ChunkRepository(db_session)
    status_repository = KnowledgeGraphChunkStatusRepository(db_session)

    paper = paper_repository.create(create_test_paper())
    chunk = chunk_repository.create(create_test_chunk(paper.id))
    status = status_repository.get_or_create(chunk.id)

    status_repository.begin_entity_attempt(status)

    assert status.entity_status == "pending"
    assert status.entity_attempts == 1
    assert status.relationship_attempts == 0
    assert status.last_error is None


def test_begin_relationship_attempt_increments_only_relationship_attempts(
    db_session,
):
    paper_repository = PaperRepository(db_session)
    chunk_repository = ChunkRepository(db_session)
    status_repository = KnowledgeGraphChunkStatusRepository(db_session)

    paper = paper_repository.create(create_test_paper())
    chunk = chunk_repository.create(create_test_chunk(paper.id))
    status = status_repository.get_or_create(chunk.id)

    status_repository.begin_relationship_attempt(status)

    assert status.relationship_status == "pending"
    assert status.relationship_attempts == 1
    assert status.entity_attempts == 0
    assert status.last_error is None


def test_completed_status_does_not_increment_attempts(db_session):
    paper_repository = PaperRepository(db_session)
    chunk_repository = ChunkRepository(db_session)
    status_repository = KnowledgeGraphChunkStatusRepository(db_session)

    paper = paper_repository.create(create_test_paper())
    chunk = chunk_repository.create(create_test_chunk(paper.id))
    status = status_repository.get_or_create(chunk.id)

    status_repository.begin_entity_attempt(status)
    status_repository.update_entity_status(status, "completed")

    assert status.entity_status == "completed"
    assert status.entity_attempts == 1


def test_failed_status_preserves_attempt_count_and_error(db_session):
    paper_repository = PaperRepository(db_session)
    chunk_repository = ChunkRepository(db_session)
    status_repository = KnowledgeGraphChunkStatusRepository(db_session)

    paper = paper_repository.create(create_test_paper())
    chunk = chunk_repository.create(create_test_chunk(paper.id))
    status = status_repository.get_or_create(chunk.id)

    status_repository.begin_entity_attempt(status)
    status_repository.update_entity_status(
        status,
        "failed",
        error="Entity extraction failed",
    )

    assert status.entity_status == "failed"
    assert status.entity_attempts == 1
    assert status.last_error == "Entity extraction failed"


def test_retry_increments_attempts_and_clears_previous_error(db_session):
    paper_repository = PaperRepository(db_session)
    chunk_repository = ChunkRepository(db_session)
    status_repository = KnowledgeGraphChunkStatusRepository(db_session)

    paper = paper_repository.create(create_test_paper())
    chunk = chunk_repository.create(create_test_chunk(paper.id))
    status = status_repository.get_or_create(chunk.id)

    status_repository.begin_entity_attempt(status)
    status_repository.update_entity_status(
        status,
        "failed",
        error="Temporary API failure",
    )

    status_repository.begin_entity_attempt(status)

    assert status.entity_status == "pending"
    assert status.entity_attempts == 2
    assert status.last_error is None
