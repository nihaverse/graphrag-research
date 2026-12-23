import uuid
from unittest.mock import Mock

import pytest

from src.knowledge_graph.entity_extractor import EntityExtractor
from src.knowledge_graph.exceptions import EntityExtractionResponseError
from src.llm.base import LLMProvider
from src.storage.models import Chunk, Entity, Paper
from src.storage.repositories import (
    EntityMentionRepository,
    EntityRepository,
)


def create_test_chunk(db_session, text):
    paper = Paper(
        title="Entity Extraction Test Paper",
        authors=["Test Author"],
        abstract="Test abstract",
        publication_year=2025,
        file_path="data/papers/entity_test.pdf",
        file_hash=uuid.uuid4().hex,
        page_count=2,
    )
    db_session.add(paper)
    db_session.flush()

    chunk = Chunk(
        paper_id=paper.id,
        chunk_index=0,
        text=text,
        page_number=1,
        token_count=len(text.split()),
    )
    db_session.add(chunk)
    db_session.flush()

    return chunk


def create_extractor(db_session, response):
    llm_provider = Mock(spec=LLMProvider)
    llm_provider.generate.return_value = response

    extractor = EntityExtractor(
        llm_provider=llm_provider,
        entity_repository=EntityRepository(db_session),
        mention_repository=EntityMentionRepository(db_session),
    )

    return extractor, llm_provider


def test_successful_entity_extraction(db_session):
    text = "BERT is a transformer model used in NLP."

    response = """
    {
        "entities": [
            {
                "entity_name": "BERT",
                "entity_type": "model",
                "surface_form": "BERT",
                "description": "A transformer model.",
                "confidence": 0.98
            }
        ]
    }
    """

    chunk = create_test_chunk(db_session, text)
    extractor, llm_provider = create_extractor(db_session, response)

    entities = extractor.extract_from_chunk(chunk.id, text)

    assert len(entities) == 1
    assert entities[0].canonical_name == "BERT"

    mentions = EntityMentionRepository(db_session).get_by_chunk(chunk.id)

    assert len(mentions) == 1
    assert mentions[0].surface_form == "BERT"
    assert mentions[0].start_offset == 0
    assert mentions[0].end_offset == 4

    llm_provider.generate.assert_called_once()


def test_multiple_occurrences_create_multiple_mentions(db_session):
    text = "BERT is useful. BERT is widely used."

    response = """
    {
        "entities": [
            {
                "entity_name": "BERT",
                "entity_type": "model",
                "surface_form": "BERT",
                "confidence": 0.95
            }
        ]
    }
    """

    chunk = create_test_chunk(db_session, text)
    extractor, _ = create_extractor(db_session, response)

    entities = extractor.extract_from_chunk(chunk.id, text)

    mentions = EntityMentionRepository(db_session).get_by_chunk(chunk.id)

    assert len(entities) == 1
    assert len(mentions) == 2

    assert (mentions[0].start_offset, mentions[0].end_offset) == (0, 4)
    assert (mentions[1].start_offset, mentions[1].end_offset) == (16, 20)


def test_existing_entity_is_reused(db_session):
    text = "BERT is a transformer model."

    existing_entity = Entity(
        canonical_name="BERT",
        normalized_name="bert",
        entity_type="model",
        description="Existing BERT entity.",
    )
    db_session.add(existing_entity)
    db_session.flush()

    response = """
    {
        "entities": [
            {
                "entity_name": "BERT",
                "entity_type": "model",
                "surface_form": "BERT",
                "confidence": 0.96
            }
        ]
    }
    """

    chunk = create_test_chunk(db_session, text)
    extractor, _ = create_extractor(db_session, response)

    entities = extractor.extract_from_chunk(chunk.id, text)

    assert len(entities) == 1
    assert entities[0].id == existing_entity.id

    all_entities = db_session.query(Entity).all()
    assert len(all_entities) == 1


def test_invalid_json_response_raises_error(db_session):
    text = "BERT is a transformer model."

    chunk = create_test_chunk(db_session, text)
    extractor, _ = create_extractor(db_session, "This is not valid JSON.")

    with pytest.raises(EntityExtractionResponseError):
        extractor.extract_from_chunk(chunk.id, text)


def test_empty_chunk_is_rejected(db_session):
    extractor, llm_provider = create_extractor(
        db_session,
        '{"entities": []}',
    )

    with pytest.raises(ValueError, match="Chunk text cannot be empty"):
        extractor.extract_from_chunk(uuid.uuid4(), "   ")

    llm_provider.generate.assert_not_called()


def test_missing_surface_form_is_skipped(db_session):
    text = "BERT is a transformer model."

    response = """
    {
        "entities": [
            {
                "entity_name": "GPT",
                "entity_type": "model",
                "surface_form": "GPT",
                "confidence": 0.95
            }
        ]
    }
    """

    chunk = create_test_chunk(db_session, text)
    extractor, _ = create_extractor(db_session, response)

    entities = extractor.extract_from_chunk(chunk.id, text)

    assert entities == []
    assert (
        EntityRepository(db_session).get_by_normalized_name(
            "gpt",
            "model",
        )
        is None
    )

    assert EntityMentionRepository(db_session).get_by_chunk(chunk.id) == []


def test_duplicate_mentions_are_not_created(db_session):
    text = "BERT is useful. BERT is widely used."

    response = """
    {
        "entities": [
            {
                "entity_name": "BERT",
                "entity_type": "model",
                "surface_form": "BERT",
                "confidence": 0.95
            },
            {
                "entity_name": "BERT",
                "entity_type": "model",
                "surface_form": "BERT",
                "confidence": 0.90
            }
        ]
    }
    """

    chunk = create_test_chunk(db_session, text)
    extractor, _ = create_extractor(db_session, response)

    extractor.extract_from_chunk(chunk.id, text)

    mentions = EntityMentionRepository(db_session).get_by_chunk(chunk.id)

    assert len(mentions) == 2

    entities = EntityRepository(db_session).get_by_type("model")
    assert len(entities) == 1
