import pytest
from pydantic import ValidationError

from src.knowledge_graph.relationship_schemas import (
    ExtractedRelationship,
    RelationshipExtractionResult,
)


def test_valid_extracted_relationship():
    relationship = ExtractedRelationship(
        source_entity="BERT",
        target_entity="NLP",
        relationship_type="USED_FOR",
        description="BERT is used for NLP tasks.",
        evidence_text="BERT is widely used for NLP tasks.",
        confidence=0.95,
    )

    assert relationship.source_entity == "BERT"
    assert relationship.target_entity == "NLP"
    assert relationship.confidence == 0.95


def test_relationship_extraction_result():
    result = RelationshipExtractionResult(
        relationships=[
            {
                "source_entity": "BERT",
                "target_entity": "NLP",
                "relationship_type": "USED_FOR",
                "evidence_text": "BERT is used for NLP.",
                "confidence": 0.95,
            }
        ]
    )

    assert len(result.relationships) == 1


def test_empty_relationship_result_is_valid():
    result = RelationshipExtractionResult()

    assert result.relationships == []


@pytest.mark.parametrize("confidence", [-0.1, 1.1])
def test_invalid_confidence_is_rejected(confidence):
    with pytest.raises(ValidationError):
        ExtractedRelationship(
            source_entity="BERT",
            target_entity="NLP",
            relationship_type="USED_FOR",
            evidence_text="BERT is used for NLP.",
            confidence=confidence,
        )


def test_empty_evidence_is_rejected():
    with pytest.raises(ValidationError):
        ExtractedRelationship(
            source_entity="BERT",
            target_entity="NLP",
            relationship_type="USED_FOR",
            evidence_text="",
            confidence=0.95,
        )
