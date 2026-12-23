import uuid
from unittest.mock import Mock

import pytest

from src.knowledge_graph.exceptions import RelationshipExtractionResponseError
from src.knowledge_graph.relationship_extractor import RelationshipExtractor
from src.llm.base import LLMProvider
from src.storage.models import (
    Chunk,
    Entity,
    EntityMention,
    Paper,
    Relationship,
    RelationshipEvidence,
)
from src.storage.repositories import (
    EntityMentionRepository,
    EntityRepository,
    RelationshipEvidenceRepository,
    RelationshipRepository,
)


def create_test_chunk(db_session, text):
    paper = Paper(
        title="Relationship Extraction Test Paper",
        authors=["Test Author"],
        abstract="Test abstract",
        publication_year=2025,
        file_path="data/papers/relationship_test.pdf",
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


def create_entity_with_mention(db_session, chunk, name, entity_type="model"):
    entity = Entity(
        canonical_name=name,
        normalized_name=name.casefold(),
        entity_type=entity_type,
    )
    db_session.add(entity)
    db_session.flush()

    mention = EntityMention(
        entity_id=entity.id,
        chunk_id=chunk.id,
        surface_form=name,
        start_offset=chunk.text.find(name),
        end_offset=chunk.text.find(name) + len(name),
        confidence=0.95,
    )
    db_session.add(mention)
    db_session.flush()

    return entity


def create_extractor(db_session, response):
    llm_provider = Mock(spec=LLMProvider)
    llm_provider.generate.return_value = response

    extractor = RelationshipExtractor(
        llm_provider=llm_provider,
        entity_repository=EntityRepository(db_session),
        mention_repository=EntityMentionRepository(db_session),
        relationship_repository=RelationshipRepository(db_session),
        evidence_repository=RelationshipEvidenceRepository(db_session),
    )

    return extractor, llm_provider


def relationship_response(
    source="BERT",
    target="NLP",
    evidence="BERT is widely used in NLP.",
):
    return f"""
    {{
        "relationships": [
            {{
                "source_entity": "{source}",
                "target_entity": "{target}",
                "relationship_type": "USED_IN",
                "description": "BERT is used in NLP.",
                "evidence_text": "{evidence}",
                "confidence": 0.95
            }}
        ]
    }}
    """


def setup_two_entities(db_session, text):
    chunk = create_test_chunk(db_session, text)

    bert = create_entity_with_mention(db_session, chunk, "BERT")
    nlp = create_entity_with_mention(
        db_session,
        chunk,
        "NLP",
        entity_type="field",
    )

    return chunk, bert, nlp


def test_successful_relationship_extraction(db_session):
    text = "BERT is widely used in NLP."

    chunk, bert, nlp = setup_two_entities(db_session, text)

    extractor, llm_provider = create_extractor(
        db_session,
        relationship_response(),
    )

    relationships = extractor.extract_from_chunk(chunk.id, text)

    assert len(relationships) == 1

    relationship = relationships[0]

    assert relationship.source_entity_id == bert.id
    assert relationship.target_entity_id == nlp.id
    assert relationship.relationship_type == "USED_IN"

    evidence = RelationshipEvidenceRepository(db_session).get_by_relationship(
        relationship.id
    )

    assert len(evidence) == 1
    assert evidence[0].chunk_id == chunk.id
    assert evidence[0].evidence_text == "BERT is widely used in NLP."

    llm_provider.generate.assert_called_once()


def test_skips_extraction_with_fewer_than_two_entities(db_session):
    text = "BERT is a transformer model."

    chunk = create_test_chunk(db_session, text)
    create_entity_with_mention(db_session, chunk, "BERT")

    extractor, llm_provider = create_extractor(
        db_session,
        '{"relationships": []}',
    )

    relationships = extractor.extract_from_chunk(chunk.id, text)

    assert relationships == []
    llm_provider.generate.assert_not_called()


def test_unknown_entity_names_are_rejected(db_session):
    text = "BERT is widely used in NLP."

    chunk, _, _ = setup_two_entities(db_session, text)

    response = relationship_response(
        source="BERT",
        target="UnknownModel",
    )

    extractor, _ = create_extractor(db_session, response)

    relationships = extractor.extract_from_chunk(chunk.id, text)

    assert relationships == []
    assert RelationshipRepository(db_session).get_for_entity(uuid.uuid4()) == []


def test_evidence_not_present_in_chunk_is_rejected(db_session):
    text = "BERT is widely used in NLP."

    chunk, _, _ = setup_two_entities(db_session, text)

    response = relationship_response(
        evidence="BERT was invented in 1990.",
    )

    extractor, _ = create_extractor(db_session, response)

    relationships = extractor.extract_from_chunk(chunk.id, text)

    assert relationships == []
    assert db_session.query(Relationship).count() == 0
    assert db_session.query(RelationshipEvidence).count() == 0


def test_existing_relationship_is_reused(db_session):
    text = "BERT is widely used in NLP."

    chunk, bert, nlp = setup_two_entities(db_session, text)

    existing_relationship = Relationship(
        source_entity_id=bert.id,
        target_entity_id=nlp.id,
        relationship_type="USED_IN",
        description="Existing relationship.",
    )
    db_session.add(existing_relationship)
    db_session.flush()

    extractor, _ = create_extractor(
        db_session,
        relationship_response(),
    )

    relationships = extractor.extract_from_chunk(chunk.id, text)

    assert len(relationships) == 1
    assert relationships[0].id == existing_relationship.id

    assert db_session.query(Relationship).count() == 1


def test_duplicate_evidence_is_not_created(db_session):
    text = "BERT is widely used in NLP."

    chunk, bert, nlp = setup_two_entities(db_session, text)

    relationship = Relationship(
        source_entity_id=bert.id,
        target_entity_id=nlp.id,
        relationship_type="used_in",
    )
    db_session.add(relationship)
    db_session.flush()

    existing_evidence = RelationshipEvidence(
        relationship_id=relationship.id,
        chunk_id=chunk.id,
        evidence_text="BERT is widely used in NLP.",
        confidence=0.95,
    )
    db_session.add(existing_evidence)
    db_session.flush()

    extractor, _ = create_extractor(
        db_session,
        relationship_response(),
    )

    relationships = extractor.extract_from_chunk(chunk.id, text)

    assert len(relationships) == 1

    evidence = RelationshipEvidenceRepository(db_session).get_by_relationship(
        relationship.id
    )

    assert len(evidence) == 1


def test_invalid_json_response_raises_error(db_session):
    text = "BERT is widely used in NLP."

    chunk, _, _ = setup_two_entities(db_session, text)

    extractor, _ = create_extractor(
        db_session,
        "This is not valid JSON.",
    )

    with pytest.raises(RelationshipExtractionResponseError):
        extractor.extract_from_chunk(chunk.id, text)


def test_self_relationship_is_rejected(db_session):
    text = "BERT is widely used in NLP."

    chunk, _, _ = setup_two_entities(db_session, text)

    response = relationship_response(
        source="BERT",
        target="BERT",
    )

    extractor, _ = create_extractor(db_session, response)

    relationships = extractor.extract_from_chunk(chunk.id, text)

    assert relationships == []
    assert db_session.query(Relationship).count() == 0
