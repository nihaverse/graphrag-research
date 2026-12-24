import logging
import re
import time

from google import genai
from google.genai import types

from src.config import get_settings
from src.embeddings.base import EmbeddingProvider
from src.embeddings.exceptions import (
    EmbeddingConfigurationError,
    EmbeddingDimensionError,
    EmbeddingProviderError,
)

logger = logging.getLogger(__name__)

RETRYABLE_HTTP_STATUS_CODES = (408, 429, 500, 502, 503, 504)


def _find_retry_delay(value) -> float | None:
    """Find Google's RetryInfo delay in an API error payload."""

    if isinstance(value, dict):
        for key, item in value.items():
            if key == "retryDelay" and isinstance(item, str):
                match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)s\s*", item)
                if match:
                    return float(match.group(1))

            delay = _find_retry_delay(item)
            if delay is not None:
                return delay

    elif isinstance(value, list):
        for item in value:
            delay = _find_retry_delay(item)
            if delay is not None:
                return delay

    return None


class GeminiEmbeddingProvider(EmbeddingProvider):
    """Generate embeddings using Google's Gemini embedding API."""

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str | None = None,
        dimensions: int | None = None,
        batch_size: int | None = None,
        client=None,
        max_retries: int = 3,
    ):
        settings = get_settings()

        self._api_key = api_key if api_key is not None else settings.embedding_api_key
        self._model_name = (
            model_name if model_name is not None else settings.embedding_model
        )
        self._dimensions = (
            dimensions if dimensions is not None else settings.embedding_dimensions
        )
        self.batch_size = (
            batch_size if batch_size is not None else settings.embedding_batch_size
        )
        self.max_retries = max_retries

        if not self._api_key and client is None:
            raise EmbeddingConfigurationError("Gemini API key is not configured.")

        if self._dimensions < 1:
            raise EmbeddingConfigurationError("Embedding dimensions must be positive.")

        if self.batch_size < 1:
            raise EmbeddingConfigurationError("Batch size must be positive.")

        if self.max_retries < 0:
            raise EmbeddingConfigurationError("Maximum retries cannot be negative.")

        self.client = client or genai.Client(
            api_key=self._api_key,
        )

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def _embed_batch(
        self,
        texts: list[str],
        task_type: str,
    ) -> list[list[float]]:
        """Generate embeddings for one batch with bounded retry handling."""

        for attempt in range(self.max_retries + 1):
            try:
                response = self.client.models.embed_content(
                    model=self.model_name,
                    contents=texts,
                    config=types.EmbedContentConfig(
                        task_type=task_type,
                        output_dimensionality=self.dimensions,
                    ),
                )

                if not response.embeddings:
                    raise EmbeddingProviderError(
                        "Gemini returned an empty embedding response."
                    )

                vectors = []

                for embedding in response.embeddings:
                    values = embedding.values

                    if values is None:
                        raise EmbeddingProviderError(
                            "Gemini returned an embedding without values."
                        )

                    vector = [float(value) for value in values]

                    if len(vector) != self.dimensions:
                        raise EmbeddingDimensionError(
                            f"Expected {self.dimensions} dimensions, "
                            f"received {len(vector)}."
                        )

                    vectors.append(vector)

                if len(vectors) != len(texts):
                    raise EmbeddingProviderError(
                        "Embedding response count does not match input count."
                    )

                return vectors

            except (EmbeddingProviderError, EmbeddingDimensionError):
                raise

            except Exception as exc:
                status_code = getattr(
                    exc,
                    "code",
                    getattr(exc, "status_code", None),
                )

                if status_code not in RETRYABLE_HTTP_STATUS_CODES:
                    raise EmbeddingProviderError(
                        "Gemini embedding request failed."
                    ) from exc

                if attempt >= self.max_retries:
                    logger.error(
                        "Gemini embedding failed after %s retries (HTTP %s).",
                        self.max_retries,
                        status_code,
                    )
                    raise EmbeddingProviderError(
                        "Gemini embedding request failed after retries."
                    ) from exc

                retry_delay = _find_retry_delay(getattr(exc, "details", None))

                if retry_delay is None:
                    retry_delay = 2**attempt

                logger.warning(
                    "Gemini returned HTTP %s. Retrying in %.2f seconds "
                    "(retry %s of %s).",
                    status_code,
                    retry_delay,
                    attempt + 1,
                    self.max_retries,
                )

                time.sleep(retry_delay)

        raise EmbeddingProviderError("Gemini embedding request failed.")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for document chunks in batches."""

        if not texts:
            return []

        if any(not text.strip() for text in texts):
            raise ValueError("Document texts cannot be empty.")

        all_vectors = []

        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]

            vectors = self._embed_batch(
                batch,
                task_type="RETRIEVAL_DOCUMENT",
            )

            all_vectors.extend(vectors)

        return all_vectors

    def embed_query(self, text: str) -> list[float]:
        """Generate an embedding for a search query."""

        if not text.strip():
            raise ValueError("Query text cannot be empty.")

        embeddings = self._embed_batch(
            [text],
            task_type="RETRIEVAL_QUERY",
        )

        return embeddings[0]
