import logging

from google import genai
from google.genai import types

from src.config import get_settings
from src.llm.base import LLMProvider
from src.llm.exceptions import (
    LLMConfigurationError,
    LLMProviderError,
)

logger = logging.getLogger(__name__)


RETRYABLE_HTTP_STATUS_CODES = [408, 429, 500, 502, 503, 504]


class GeminiLLMProvider(LLMProvider):
    """Generate text using Google's Gemini API."""

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
        client=None,
        max_retries: int | None = None,
    ):
        settings = get_settings()

        self._api_key = api_key if api_key is not None else settings.embedding_api_key
        self._model_name = model_name or settings.llm_model
        self.temperature = (
            temperature if temperature is not None else settings.llm_temperature
        )
        self.max_output_tokens = (
            max_output_tokens
            if max_output_tokens is not None
            else settings.llm_max_output_tokens
        )
        self.max_retries = (
            max_retries if max_retries is not None else settings.llm_max_retries
        )

        if not self._api_key and client is None:
            raise LLMConfigurationError("Gemini API key is not configured.")

        if not 0 <= self.temperature <= 2:
            raise LLMConfigurationError("Temperature must be between 0 and 2.")

        if self.max_output_tokens < 1:
            raise LLMConfigurationError("Maximum output tokens must be positive.")

        if self.max_retries < 1:
            raise LLMConfigurationError("Maximum retries must be positive.")

        self.client = client or genai.Client(
            api_key=self._api_key,
            http_options=types.HttpOptions(
                retry_options=types.HttpRetryOptions(
                    attempts=self.max_retries,
                    initial_delay=1.0,
                    max_delay=8.0,
                    http_status_codes=RETRYABLE_HTTP_STATUS_CODES,
                )
            ),
        )

    @property
    def model_name(self) -> str:
        return self._model_name

    def generate(
        self,
        prompt: str,
        system_instruction: str | None = None,
    ) -> str:
        """Generate a text response from Gemini."""

        if not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=self.temperature,
                    max_output_tokens=self.max_output_tokens,
                ),
            )

            generated_text = response.text

            if not generated_text or not generated_text.strip():
                raise LLMProviderError("Gemini returned an empty generation response.")

            return generated_text.strip()

        except LLMProviderError:
            raise

        except Exception as exc:
            logger.exception("Gemini text generation failed.")
            raise LLMProviderError("Gemini generation request failed.") from exc
