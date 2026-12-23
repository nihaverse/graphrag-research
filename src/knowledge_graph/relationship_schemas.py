from pydantic import BaseModel, ConfigDict, Field


class ExtractedRelationship(BaseModel):
    """A relationship identified between two extracted entities."""

    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="ignore",
    )

    source_entity: str = Field(min_length=1, max_length=500)
    target_entity: str = Field(min_length=1, max_length=500)
    relationship_type: str = Field(min_length=1, max_length=200)
    description: str | None = Field(default=None, max_length=2000)
    evidence_text: str = Field(min_length=1, max_length=5000)
    confidence: float = Field(ge=0.0, le=1.0)


class RelationshipExtractionResult(BaseModel):
    """Structured output returned by relationship extraction."""

    model_config = ConfigDict(extra="forbid")

    relationships: list[ExtractedRelationship] = Field(default_factory=list)
