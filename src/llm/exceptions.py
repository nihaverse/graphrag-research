class LLMError(Exception):
    """Base exception for LLM operations."""


class LLMConfigurationError(LLMError):
    """Invalid or missing LLM configuration."""


class LLMProviderError(LLMError):
    """Error returned by the LLM provider."""
