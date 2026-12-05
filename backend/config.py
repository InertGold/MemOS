"""Centralized configuration and Phase 1 hyperparameters for MemOS."""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR: Path = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Application settings loaded from environment variables or defaults."""

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Storage paths
    storage_dir: Path = Field(default=BASE_DIR / "storage")
    blobs_dir: Path = Field(default=BASE_DIR / "storage" / "blobs")
    chroma_dir: Path = Field(default=BASE_DIR / "storage" / "chroma")
    sqlite_db_path: Path = Field(default=BASE_DIR / "storage" / "memos.db")
    database_url: str | None = Field(default=None)

    # Vector store
    chroma_collection_name: str = Field(default="memory_embeddings")

    # LLM / Embedding provider settings
    ACTIVE_PROVIDER: str = Field(default="gemini")
    GEMINI_API_KEY: Optional[str] = Field(default=None)
    GEMINI_MODEL: str = Field(default="gemini-3.5-flash-lite")
    GEMINI_EMBEDDING_MODEL: str = Field(default="gemini-embedding-001")

    openai_api_key: str | None = Field(default=None)
    openai_embedding_model: str = Field(default="text-embedding-3-small")
    openai_summary_model: str = Field(default="gpt-4o-mini")
    openai_chat_model: str = Field(default="gpt-4o-mini")

    # Core memory management hyperparameters
    token_budget: int = Field(default=2048, ge=1)
    w1_recency: float = Field(default=0.20, ge=0.0, le=1.0)
    w2_frequency: float = Field(default=0.15, ge=0.0, le=1.0)
    w3_relevance: float = Field(default=0.55, ge=0.0, le=1.0)
    w4_pin: float = Field(default=0.10, ge=0.0, le=1.0)
    max_freq: int = Field(default=8, ge=1)

    hot_threshold: float = Field(default=0.60, ge=0.0, le=1.0)
    warm_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    cold_threshold: float = Field(default=0.15, ge=0.0, le=1.0)
    hysteresis_band: float = Field(default=0.03, ge=0.0, le=1.0)

    retrieval_threshold: float = Field(default=0.40, ge=0.0, le=1.0)
    retrieval_top_k: int = Field(default=5, ge=1)
    compression_ratio_target: float = Field(default=0.30, gt=0.0, le=1.0)

    def resolved_database_url(self) -> str:
        """Return the configured SQLAlchemy database URL."""
        if self.database_url:
            return self.database_url
        return f"sqlite:///{self.sqlite_db_path.resolve().as_posix()}"


settings = Settings()

# Tunable constants exported directly for core engine modules
TOKEN_BUDGET: int = settings.token_budget

W1_RECENCY: float = settings.w1_recency
W2_FREQUENCY: float = settings.w2_frequency
W3_RELEVANCE: float = settings.w3_relevance
W4_PIN: float = settings.w4_pin
MAX_FREQ: int = settings.max_freq

HOT_THRESHOLD: float = settings.hot_threshold
WARM_THRESHOLD: float = settings.warm_threshold
COLD_THRESHOLD: float = settings.cold_threshold
HYSTERESIS_BAND: float = settings.hysteresis_band

RETRIEVAL_THRESHOLD: float = settings.retrieval_threshold
TOP_K: int = settings.retrieval_top_k
COMPRESSION_RATIO_TARGET: float = settings.compression_ratio_target

DEFAULT_SYSTEM_PROMPT: str = (
    "You are a helpful AI assistant backed by MemOS managed memory. "
    "Use the provided active, compressed, and paged-in memories accurately."
)


@dataclass(frozen=True)
class ScoringWeights:
    """Weights for the four components of the adaptive memory scoring formula."""

    w1: float = W1_RECENCY
    w2: float = W2_FREQUENCY
    w3: float = W3_RELEVANCE
    w4: float = W4_PIN


DEFAULT_WEIGHTS = ScoringWeights()

