from pydantic import BaseModel, ConfigDict, Field


class ExtractedEntity(BaseModel):
    """An entity identified in a research-paper chunk."""

    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid",
    )

    entity_name: str = Field(min_length=1, max_length=500)
    entity_type: str = Field(min_length=1, max_length=100)
    surface_form: str = Field(min_length=1, max_length=500)
    description: str | None = Field(default=None, max_length=2000)
    confidence: float = Field(ge=0.0, le=1.0)


class EntityExtractionResult(BaseModel):
    """Structured output returned by the entity extraction LLM."""

    model_config = ConfigDict(extra="forbid")

    entities: list[ExtractedEntity] = Field(default_factory=list)
