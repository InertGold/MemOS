"""Shared FastAPI dependencies and state helpers for MemOS API routes."""

from collections.abc import Generator, Sequence

from fastapi import Request
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.config import TOKEN_BUDGET, settings
from backend.models.orm import DecisionLog, Memory
from backend.models.schemas import MemoryTier
from backend.providers.base import ModelProvider
from backend.providers.gemini_provider import GeminiProvider
from backend.providers.openai_provider import OpenAIProvider
from backend.providers.registry import ProviderRegistry
from backend.storage.blob_store import BlobStore
from backend.storage.db import SessionLocal
from backend.storage.vector_store import VectorStore


def get_db(request: Request) -> Generator[Session, None, None]:
    """Yield a request-scoped SQLAlchemy session and guarantee cleanup."""
    session_factory = getattr(request.app.state, "session_factory", None) or SessionLocal
    session = session_factory()
    try:
        yield session
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_blob_store(request: Request) -> BlobStore:
    """Return the application-scoped BlobStore instance."""
    store = getattr(request.app.state, "blob_store", None)
    if store is None:
        store = BlobStore()
        request.app.state.blob_store = store
    return store


def get_vector_store(request: Request) -> VectorStore:
    """Return the application-scoped VectorStore instance."""
    store = getattr(request.app.state, "vector_store", None)
    if store is None:
        store = VectorStore()
        request.app.state.vector_store = store
    return store


def create_model_provider(active_provider: str | None = None) -> ModelProvider:
    """Instantiate the configured ModelProvider based on ``ACTIVE_PROVIDER``."""
    selected = (active_provider or settings.ACTIVE_PROVIDER or "gemini").strip().lower()
    if selected == "gemini":
        return GeminiProvider()
    if selected in {"openai", "openai_compatible"}:
        return OpenAIProvider()
    raise ValueError(
        f"Unsupported ACTIVE_PROVIDER {selected!r}. Expected 'gemini' or 'openai'."
    )


def get_provider_registry(request: Request) -> ProviderRegistry:
    """Return the application-scoped ProviderRegistry instance."""
    registry = getattr(request.app.state, "provider_registry", None)
    if registry is None:
        registry = ProviderRegistry()
        request.app.state.provider_registry = registry
    return registry


def get_model_provider(request: Request) -> ModelProvider:
    """Resolve the active ModelProvider dynamically from ProviderRegistry."""
    explicit_provider = getattr(request.app.state, "provider", None)
    if explicit_provider is not None:
        return explicit_provider
    return get_provider_registry(request).get_active_provider()


def get_token_budget(request: Request) -> int:
    """Return the configured active context token budget."""
    return int(getattr(request.app.state, "token_budget", TOKEN_BUDGET))


def resolve_current_turn(db: Session) -> int:
    """Compute the latest observed turn number from SQLite metadata and logs."""
    max_created = db.scalar(select(func.max(Memory.created_turn))) or 0
    max_accessed = db.scalar(select(func.max(Memory.last_access_turn))) or 0
    max_logged = db.scalar(select(func.max(DecisionLog.turn))) or 0
    return max(int(max_created), int(max_accessed), int(max_logged), 0)


def resolve_next_turn(db: Session) -> int:
    """Return the next monotonically increasing turn number."""
    return resolve_current_turn(db) + 1


def count_memories_by_tier(memories: Sequence[Memory]) -> dict[str, int]:
    """Count memories grouped by lifecycle tier."""
    counts = {tier.value: 0 for tier in MemoryTier}
    for mem in memories:
        tier_val = mem.tier.value if isinstance(mem.tier, MemoryTier) else str(mem.tier)
        counts[tier_val] = counts.get(tier_val, 0) + 1
    return counts
