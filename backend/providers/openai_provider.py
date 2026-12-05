"""OpenAI and OpenAI-compatible SDK implementation of ModelProvider."""

import os
import threading
from typing import Callable, Optional, TypeVar

from openai import (
    APIStatusError,
    AuthenticationError,
    OpenAI,
    PermissionDeniedError,
    RateLimitError,
)

from backend.config import settings
from backend.providers.base import ModelProvider

DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"

_SUMMARIZE_SYSTEM_PROMPT = (
    "You are a precise memory compression engine. Summarize the provided conversation "
    "memory into a concise factual record. Preserve all proper nouns, technical choices, "
    "numbers, identifiers, constraints, and decisions verbatim. Do not invent details."
)

_T = TypeVar("_T")


def _clean_api_keys(
    api_key: Optional[str] = None,
    api_keys: Optional[list[str]] = None,
) -> list[str]:
    """Normalize and deduplicate API keys while preserving order."""
    raw_items: list[str] = []
    if api_keys is not None:
        raw_items.extend(api_keys)
    if api_key is not None:
        raw_items.append(api_key)

    cleaned: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        stripped = (item or "").strip()
        if stripped and stripped not in seen:
            seen.add(stripped)
            cleaned.append(stripped)
    return cleaned


def _is_rotatable_error(exc: Exception) -> bool:
    """Return True if ``exc`` represents a rate-limit or auth failure suitable for key rotation."""
    if isinstance(exc, (RateLimitError, AuthenticationError, PermissionDeniedError)):
        return True
    status_code = getattr(exc, "status_code", None)
    if isinstance(exc, APIStatusError) and status_code in {401, 403, 429}:
        return True
    if status_code in {401, 403, 429}:
        return True

    msg = str(exc).lower()
    rotatable_markers = (
        "429",
        "rate limit",
        "rate_limit",
        "too many requests",
        "401",
        "403",
        "unauthorized",
        "authentication",
        "invalid api key",
        "invalid_api_key",
        "incorrect api key",
    )
    return any(marker in msg for marker in rotatable_markers)


class OpenAIProvider(ModelProvider):
    """ModelProvider backed by the OpenAI SDK with multi-key rotation and custom endpoints."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        api_keys: Optional[list[str]] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        embedding_model: Optional[str] = None,
        summary_model: Optional[str] = None,
        chat_model: Optional[str] = None,
        embedding_provider: Optional[ModelProvider] = None,
    ) -> None:
        normalized_base = (base_url or DEFAULT_OPENAI_BASE_URL).strip().rstrip("/")
        self.base_url: str = normalized_base or DEFAULT_OPENAI_BASE_URL
        self.model: str = (model or chat_model or settings.openai_chat_model).strip()
        self.embedding_model_name: str = (
            embedding_model or settings.openai_embedding_model
        ).strip()
        self.summary_model_name: str = (
            summary_model or model or settings.openai_summary_model
        ).strip()
        self.chat_model_name: str = (
            chat_model or model or settings.openai_chat_model
        ).strip()
        self.embedding_provider: Optional[ModelProvider] = embedding_provider

        self._explicit_keys_passed = api_keys is not None or api_key is not None
        resolved_keys = _clean_api_keys(api_key=api_key, api_keys=api_keys)
        if not self._explicit_keys_passed:
            env_key = settings.openai_api_key or os.getenv("OPENAI_API_KEY")
            resolved_keys = _clean_api_keys(api_key=env_key)

        self._api_keys: list[str] = resolved_keys
        self._api_key: Optional[str] = resolved_keys[0] if resolved_keys else None
        self._key_index: int = 0
        self._lock = threading.Lock()
        self._clients: dict[str, OpenAI] = {}

    def _effective_keys(self) -> list[str]:
        """Return configured keys or fall back to environment when constructed with defaults."""
        if self._api_keys:
            return list(self._api_keys)
        if not self._explicit_keys_passed:
            env_key = settings.openai_api_key or os.getenv("OPENAI_API_KEY")
            env_keys = _clean_api_keys(api_key=env_key)
            if env_keys:
                return env_keys
        return []

    def _get_client_for_key(self, key: str) -> OpenAI:
        """Get or lazily construct a cached ``OpenAI`` client for ``key``."""
        with self._lock:
            client = self._clients.get(key)
            if client is None:
                client = OpenAI(api_key=key, base_url=self.base_url)
                self._clients[key] = client
            return client

    @property
    def client(self) -> OpenAI:
        """Return an initialized OpenAI client for the current key or raise if unconfigured."""
        keys = self._effective_keys()
        if not keys:
            raise RuntimeError(
                "No OpenAI-compatible API key is configured. Set OPENAI_API_KEY in .env "
                "or configure at least one API key in Provider Settings."
            )
        with self._lock:
            idx = self._key_index % len(keys)
        return self._get_client_for_key(keys[idx])

    def _execute_with_failover(self, fn: Callable[[OpenAI], _T]) -> _T:
        """Execute ``fn(client)`` using round-robin key selection and failover on 429/auth errors."""
        keys = self._effective_keys()
        if not keys:
            raise RuntimeError(
                "No OpenAI-compatible API key is configured. Set OPENAI_API_KEY in .env "
                "or configure at least one API key in Provider Settings."
            )

        with self._lock:
            n = len(keys)
            start_idx = self._key_index % n
            self._key_index = (self._key_index + 1) % n

        last_exc: Optional[Exception] = None
        for offset in range(n):
            key = keys[(start_idx + offset) % n]
            client = self._get_client_for_key(key)
            try:
                return fn(client)
            except Exception as exc:
                last_exc = exc
                if offset + 1 < n and _is_rotatable_error(exc):
                    continue
                raise

        assert last_exc is not None  # pragma: no cover - loop always executes when n >= 1
        raise last_exc

    def get_embedding(self, text: str) -> list[float]:
        """Compute embedding vector, falling back to ``embedding_provider`` if endpoint fails."""
        try:
            response = self._execute_with_failover(
                lambda client: client.embeddings.create(
                    model=self.embedding_model_name,
                    input=text,
                )
            )
            return list(response.data[0].embedding)
        except Exception:
            if self.embedding_provider is not None:
                return self.embedding_provider.get_embedding(text)
            raise

    def summarize(self, text: str, max_tokens: int = 150) -> str:
        """Compress ``text`` in a single pass using the configured summary model."""
        response = self._execute_with_failover(
            lambda client: client.chat.completions.create(
                model=self.summary_model_name,
                messages=[
                    {"role": "system", "content": _SUMMARIZE_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            f"Summarize the following memory in at most {max_tokens} tokens:\n\n{text}"
                        ),
                    },
                ],
                max_tokens=max_tokens,
                temperature=0.2,
            )
        )
        return (response.choices[0].message.content or "").strip()

    def generate(
        self,
        messages: list[dict[str, str]],
        max_tokens: Optional[int] = None,
        temperature: float = 0.7,
    ) -> str:
        """Generate a chat completion using the configured OpenAI-compatible chat model."""
        kwargs: dict[str, object] = {
            "model": self.chat_model_name,
            "messages": messages,
            "temperature": temperature,
        }
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens

        response = self._execute_with_failover(
            lambda client: client.chat.completions.create(**kwargs)
        )
        return (response.choices[0].message.content or "").strip()
