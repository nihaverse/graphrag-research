from unittest.mock import MagicMock

import pytest

from src.llm.exceptions import LLMProviderError
from src.llm.gemini_provider import GeminiLLMProvider


def test_gemini_generate_success():
    client = MagicMock()
    client.models.generate_content.return_value.text = "Generated research answer."

    provider = GeminiLLMProvider(
        api_key="test-key",
        client=client,
    )

    result = provider.generate(
        prompt="Explain GraphRAG.",
        system_instruction="Answer accurately.",
    )

    assert result == "Generated research answer."
    client.models.generate_content.assert_called_once()


def test_gemini_rejects_empty_prompt():
    client = MagicMock()
    provider = GeminiLLMProvider(api_key="test-key", client=client)

    with pytest.raises(ValueError, match="Prompt cannot be empty"):
        provider.generate("   ")

    client.models.generate_content.assert_not_called()


def test_gemini_rejects_empty_response():
    client = MagicMock()
    client.models.generate_content.return_value.text = ""

    provider = GeminiLLMProvider(api_key="test-key", client=client)

    with pytest.raises(LLMProviderError, match="empty generation response"):
        provider.generate("Explain GraphRAG.")


def test_gemini_wraps_api_failure():
    client = MagicMock()
    client.models.generate_content.side_effect = RuntimeError("API unavailable")

    provider = GeminiLLMProvider(api_key="test-key", client=client)

    with pytest.raises(LLMProviderError, match="generation request failed"):
        provider.generate("Explain GraphRAG.")
