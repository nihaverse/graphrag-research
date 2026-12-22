from abc import ABC, abstractmethod


class LLMProvider(ABC):
    """Provider-independent interface for text generation."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return the configured model name."""

    @abstractmethod
    def generate(
        self,
        prompt: str,
        system_instruction: str | None = None,
    ) -> str:
        """Generate text from a prompt."""
