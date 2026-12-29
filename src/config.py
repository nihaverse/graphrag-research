from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central application configuration."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = "GraphRAG Research Assistant"
    app_env: str = "development"
    debug: bool = False

    # Database
    database_url: str = Field(
        default=(
            "postgresql+psycopg://graphrag:graphrag_dev@localhost:5432/graphrag_db"
        ),
        repr=False,
    )

    # File storage
    pdf_storage_dir: Path = Path("data/papers")
    faiss_index_dir: Path = Path("data/faiss")

    # Embedding provider
    embedding_provider: str = "gemini"
    embedding_api_key: str | None = Field(default=None, repr=False)
    embedding_model: str = "gemini-embedding-001"
    embedding_api_url: str | None = None

    embedding_dimensions: int = Field(default=768, ge=1)
    embedding_batch_size: int = Field(default=32, ge=1, le=256)
    vector_index_batch_size: int = Field(default=8, ge=1, le=256)
    vector_index_batch_delay_seconds: float = Field(default=15.0, ge=0)

    # LLM provider
    llm_provider: str = "gemini"
    llm_model: str = "gemini-3.5-flash-lite"
    llm_temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    llm_max_output_tokens: int = Field(default=2048, ge=1)
    llm_max_retries: int = Field(default=3, ge=1)

    def create_storage_directories(self) -> None:
        """Create required local storage directories."""
        self.pdf_storage_dir.mkdir(parents=True, exist_ok=True)
        self.faiss_index_dir.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached application settings instance."""
    return Settings()
