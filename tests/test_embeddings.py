from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.embeddings.exceptions import (
    EmbeddingDimensionError,
    EmbeddingProviderError,
)
from src.embeddings.gemini_provider import GeminiEmbeddingProvider


@pytest.fixture
def mock_client():
    return MagicMock()


@pytest.fixture
def provider(mock_client):
    return GeminiEmbeddingProvider(
        api_key="test-api-key",
        model_name="gemini-embedding-001",
        dimensions=768,
        batch_size=2,
        client=mock_client,
    )


def create_response(count=1, dimensions=768):
    embeddings = [SimpleNamespace(values=[0.1] * dimensions) for _ in range(count)]

    return SimpleNamespace(embeddings=embeddings)


def test_embed_documents(provider, mock_client):
    mock_client.models.embed_content.return_value = create_response(
        count=2,
    )

    result = provider.embed_documents(["First research chunk", "Second research chunk"])

    assert len(result) == 2
    assert len(result[0]) == 768
    assert len(result[1]) == 768

    config = mock_client.models.embed_content.call_args.kwargs["config"]
    assert config.task_type == "RETRIEVAL_DOCUMENT"


def test_embed_query(provider, mock_client):
    mock_client.models.embed_content.return_value = create_response()

    result = provider.embed_query("What is GraphRAG?")

    assert len(result) == 768

    config = mock_client.models.embed_content.call_args.kwargs["config"]
    assert config.task_type == "RETRIEVAL_QUERY"


def test_document_batch_processing(provider, mock_client):
    mock_client.models.embed_content.side_effect = [
        create_response(count=2),
        create_response(count=1),
    ]

    result = provider.embed_documents(["Chunk one", "Chunk two", "Chunk three"])

    assert len(result) == 3
    assert mock_client.models.embed_content.call_count == 2


def test_empty_document_list(provider, mock_client):
    result = provider.embed_documents([])

    assert result == []
    mock_client.models.embed_content.assert_not_called()


def test_reject_empty_document_text(provider):
    with pytest.raises(ValueError):
        provider.embed_documents(["Valid text", "   "])


def test_reject_empty_query(provider):
    with pytest.raises(ValueError):
        provider.embed_query("   ")


def test_dimension_mismatch(provider, mock_client):
    mock_client.models.embed_content.return_value = create_response(
        dimensions=512,
    )

    with pytest.raises(EmbeddingDimensionError):
        provider.embed_documents(["Research text"])


def test_api_failure_is_wrapped(provider, mock_client):
    mock_client.models.embed_content.side_effect = RuntimeError("Simulated API failure")

    with pytest.raises(EmbeddingProviderError):
        provider.embed_query("Test query")

    assert mock_client.models.embed_content.call_count == 1


class MockAPIError(Exception):
    def __init__(self, code, details=None):
        self.code = code
        self.details = details or {}
        super().__init__(f"HTTP {code}")


def test_retries_after_rate_limit(provider, mock_client, monkeypatch):
    sleep_calls = []
    monkeypatch.setattr(
        "src.embeddings.gemini_provider.time.sleep",
        lambda delay: sleep_calls.append(delay),
    )

    rate_limit_error = MockAPIError(
        429,
        {
            "error": {
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.RetryInfo",
                        "retryDelay": "36s",
                    }
                ]
            }
        },
    )

    mock_client.models.embed_content.side_effect = [
        rate_limit_error,
        create_response(),
    ]

    result = provider.embed_query("What is GraphRAG?")

    assert len(result) == 768
    assert mock_client.models.embed_content.call_count == 2
    assert sleep_calls == [36.0]


def test_retries_after_server_error(provider, mock_client, monkeypatch):
    sleep_calls = []
    monkeypatch.setattr(
        "src.embeddings.gemini_provider.time.sleep",
        lambda delay: sleep_calls.append(delay),
    )

    mock_client.models.embed_content.side_effect = [
        MockAPIError(503),
        create_response(),
    ]

    result = provider.embed_query("What is GraphRAG?")

    assert len(result) == 768
    assert mock_client.models.embed_content.call_count == 2
    assert sleep_calls == [1]


def test_non_retryable_error_fails_immediately(
    provider,
    mock_client,
    monkeypatch,
):
    sleep_calls = []
    monkeypatch.setattr(
        "src.embeddings.gemini_provider.time.sleep",
        lambda delay: sleep_calls.append(delay),
    )

    mock_client.models.embed_content.side_effect = MockAPIError(400)

    with pytest.raises(EmbeddingProviderError):
        provider.embed_query("What is GraphRAG?")

    assert mock_client.models.embed_content.call_count == 1
    assert sleep_calls == []


def test_retry_limit_is_respected(provider, mock_client, monkeypatch):
    sleep_calls = []
    monkeypatch.setattr(
        "src.embeddings.gemini_provider.time.sleep",
        lambda delay: sleep_calls.append(delay),
    )

    mock_client.models.embed_content.side_effect = MockAPIError(503)

    with pytest.raises(EmbeddingProviderError):
        provider.embed_query("What is GraphRAG?")

    assert mock_client.models.embed_content.call_count == 4
    assert sleep_calls == [1, 2, 4]
