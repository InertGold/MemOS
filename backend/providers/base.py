"""Abstract ModelProvider interface for LLM, embedding, and token operations."""

from abc import ABC, abstractmethod
from typing import Optional

import tiktoken


class ModelProvider(ABC):
    """Abstract base class decoupling MemOS from specific LLM/embedding vendors."""

    embedding_model_name: str
    summary_model_name: str
    chat_model_name: str

    @abstractmethod
    def get_embedding(self, text: str) -> list[float]:
        """Compute a dense embedding vector for ``text``."""

    @abstractmethod
    def summarize(self, text: str, max_tokens: int = 150) -> str:
        """Produce a single-pass, fact-preserving summary within ``max_tokens``."""

    @abstractmethod
    def generate(
        self,
        messages: list[dict[str, str]],
        max_tokens: Optional[int] = None,
        temperature: float = 0.7,
    ) -> str:
        """Generate an assistant response from OpenAI-style chat messages."""

    def count_tokens(self, text: str, model: Optional[str] = None) -> int:
        """Count tokens using ``tiktoken`` for the target model."""
        if not text:
            return 0
        target_model = model or getattr(self, "chat_model_name", "gpt-4o-mini")
        try:
            encoding = tiktoken.encoding_for_model(target_model)
        except KeyError:
            encoding = tiktoken.get_encoding("cl100k_base")
        return len(encoding.encode(text))
