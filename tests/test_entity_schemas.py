import pytest
from pydantic import ValidationError

from src.knowledge_graph.schemas import (
    EntityExtractionResult,
    ExtractedEntity,
)


def test_valid_extracted_entity():
    entity = ExtractedEntity(
        entity_name="Graph Neural Network",
        entity_type="method",
        surface_form="graph neural networks",
        description="A neural network operating on graph structures.",
        confidence=0.95,
    )

    assert entity.entity_name == "Graph Neural Network"
    assert entity.entity_type == "method"
    assert entity.confidence == 0.95


def test_entity_extraction_result():
    result = EntityExtractionResult(
        entities=[
            {
                "entity_name": "BERT",
                "entity_type": "model",
                "surface_form": "BERT",
                "confidence": 0.98,
            }
        ]
    )

    assert len(result.entities) == 1
    assert result.entities[0].entity_name == "BERT"


def test_empty_entity_result_is_valid():
    result = EntityExtractionResult()

    assert result.entities == []


@pytest.mark.parametrize(
    "confidence",
    [-0.1, 1.1],
)
def test_invalid_confidence_is_rejected(confidence):
    with pytest.raises(ValidationError):
        ExtractedEntity(
            entity_name="BERT",
            entity_type="model",
            surface_form="BERT",
            confidence=confidence,
        )


def test_empty_entity_name_is_rejected():
    with pytest.raises(ValidationError):
        ExtractedEntity(
            entity_name="",
            entity_type="model",
            surface_form="BERT",
            confidence=0.9,
        )
