"""Google Gemini SDK implementation of ModelProvider."""

import os
from typing import Any, Optional

try:
    from google import genai
    from google.genai import types
except ImportError:  # pragma: no cover - allows offline tests before google-genai install
    genai = None  # type: ignore[assignment]
    types = None  # type: ignore[assignment]

from backend.config import settings
from backend.providers.base import ModelProvider

_SUMMARIZE_SYSTEM_PROMPT = (
    "You are a precise memory compression engine. Summarize the provided conversation "
    "memory into a concise factual record. Preserve all proper nouns, technical choices, "
    "numbers, identifiers, constraints, and decisions verbatim. Do not invent details."
)


class GeminiProvider(ModelProvider):
    """ModelProvider backed by the official Google GenAI Python SDK."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        embedding_model: Optional[str] = None,
        summary_model: Optional[str] = None,
        chat_model: Optional[str] = None,
    ) -> None:
        self.model = model or chat_model or settings.GEMINI_MODEL
        self.embedding_model_name = embedding_model or settings.GEMINI_EMBEDDING_MODEL
        self.summary_model_name = summary_model or self.model
        self.chat_model_name = chat_model or self.model

        self._api_key = self._resolve_api_key(api_key)
        self._client: Any = (
            genai.Client(api_key=self._api_key) if (self._api_key and genai is not None) else None
        )

    @staticmethod
    def _require_genai() -> None:
        if genai is None or types is None:
            raise ImportError(
                "google-genai is not installed. Install it with 'pip install google-genai'."
            )

    def _resolve_api_key(self, explicit_key: Optional[str] = None) -> Optional[str]:
        return explicit_key or getattr(self, "_api_key", None) or settings.GEMINI_API_KEY or os.getenv("GEMINI_API_KEY")

    @property
    def client(self) -> Any:
        """Return an initialized GenAI client or raise if no API key is configured."""
        self._require_genai()
        if self._client is None:
            resolved_key = self._resolve_api_key()
            if not resolved_key:
                raise RuntimeError(
                    "GEMINI_API_KEY is not configured. Set GEMINI_API_KEY in the environment "
                    "or pass api_key to GeminiProvider."
                )
            self._api_key = resolved_key
            self._client = genai.Client(api_key=resolved_key)
        return self._client

    def get_embedding(self, text: str) -> list[float]:
        """Compute embedding vector using the Google GenAI embedding endpoint."""
        result = self.client.models.embed_content(
            model=self.embedding_model_name,
            contents=text,
        )
        return [float(value) for value in result.embeddings[0].values]

    def _generate_with_config(
        self,
        model: str,
        contents: Any,
        system_instruction: Optional[str],
        max_tokens: Optional[int],
        temperature: float,
    ) -> str:
        """Execute a Gemini content generation request with unified config handling."""
        response = self.client.models.generate_content(
            model=model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                max_output_tokens=max_tokens,
                temperature=temperature,
            ),
        )
        return (response.text or "").strip()

    def summarize(self, text: str, max_tokens: int = 150) -> str:
        """Compress ``text`` in a single pass using the configured Gemini model."""
        return self._generate_with_config(
            model=self.summary_model_name,
            contents=f"Summarize the following memory in at most {max_tokens} tokens:\n\n{text}",
            system_instruction=_SUMMARIZE_SYSTEM_PROMPT,
            max_tokens=max_tokens,
            temperature=0.2,
        )

    def generate(
        self,
        messages: list[dict[str, str]],
        max_tokens: Optional[int] = None,
        temperature: float = 0.7,
    ) -> str:
        """Generate a chat response by mapping OpenAI-style messages to Gemini contents."""
        self._require_genai()
        system_parts: list[str] = []
        contents: list[Any] = []

        for message in messages:
            role = (message.get("role") or "user").strip().lower()
            content = message.get("content") or ""
            if role == "system":
                if content:
                    system_parts.append(content)
                continue

            gemini_role = "model" if role == "assistant" else "user"
            contents.append(
                types.Content(
                    role=gemini_role,
                    parts=[types.Part.from_text(text=content)],
                )
            )

        if not contents:
            contents = [
                types.Content(
                    role="user",
                    parts=[types.Part.from_text(text="")],
                )
            ]

        system_instruction = "\n\n".join(system_parts) if system_parts else None
        return self._generate_with_config(
            model=self.chat_model_name,
            contents=contents,
            system_instruction=system_instruction,
            max_tokens=max_tokens,
            temperature=temperature,
        )

    def count_tokens(self, text: str, model: Optional[str] = None) -> int:
        """Count tokens via Gemini ``count_tokens`` with an offline ``tiktoken`` fallback."""
        if not text:
            return 0

        target_model = model or self.model
        if self._client is not None or (self._resolve_api_key() and genai is not None):
            try:
                result = self.client.models.count_tokens(
                    model=target_model,
                    contents=text,
                )
                if result.total_tokens is not None:
                    return int(result.total_tokens)
            except Exception:
                pass

        return super().count_tokens(text, model=target_model)
