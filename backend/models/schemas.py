"""Pydantic schemas and domain enums for MemOS."""

from enum import Enum
import json
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class MemoryTier(str, Enum):
    """Lifecycle tiers for managed memory units."""

    HOT = "HOT"
    WARM = "WARM"
    COLD = "COLD"
    ARCHIVE = "ARCHIVE"


class DecisionAction(str, Enum):
    """Auditable memory management actions recorded in decision_log."""

    EVICT = "evict"
    COMPRESS = "compress"
    PAGE_IN = "page_in"
    PIN = "pin"
    UNPIN = "unpin"
    FORCE_EVICT = "force_evict"
    RESTORE = "restore"
    EXPAND = "expand"
    ROLLBACK = "rollback"
    BRANCH = "branch"


class MemorySchema(BaseModel):
    """Schema representing a row in the memories table."""

    model_config = ConfigDict(from_attributes=True)

    memory_id: str
    created_turn: int
    last_access_turn: int
    access_count: int = 0
    tier: MemoryTier = MemoryTier.HOT
    pinned: bool = False
    topic_label: Optional[str] = None
    token_count: int = 0


class VersionDecisionItem(BaseModel):
    """Compact decision entry stored inside a version commit manifest."""

    action: DecisionAction
    memory: Optional[str] = None
    reason: str
    score: Optional[float] = None


class VersionSchema(BaseModel):
    """Schema representing a row in the versions table."""

    model_config = ConfigDict(from_attributes=True)

    version_id: str
    parent_version: Optional[str] = None
    branch_id: str = "main"
    timestamp: str
    topic_label: Optional[str] = None
    active_memories_json: str = "[]"
    warm_memories_json: str = "[]"
    decision_log_json: str = "[]"

    @property
    def active_memories(self) -> list[str]:
        """Return parsed HOT memory IDs from ``active_memories_json``."""
        return list(json.loads(self.active_memories_json or "[]"))

    @property
    def warm_memories(self) -> list[str]:
        """Return parsed WARM memory IDs from ``warm_memories_json``."""
        return list(json.loads(self.warm_memories_json or "[]"))

    @property
    def decision_log(self) -> list[dict[str, Any]]:
        """Return parsed decision log entries from ``decision_log_json``."""
        return list(json.loads(self.decision_log_json or "[]"))


class BranchInfo(BaseModel):
    """Metadata describing a memory version branch and its current head."""

    model_config = ConfigDict(from_attributes=True)

    branch_id: str
    parent_version: Optional[str] = None
    head_version_id: Optional[str] = None
    is_active: bool = False
    commit_count: int = 0


class DecisionLogSchema(BaseModel):
    """Schema representing a row in the decision_log table."""

    model_config = ConfigDict(from_attributes=True)

    id: Optional[int] = None
    turn: int
    action: DecisionAction
    memory_id: Optional[str] = None
    score: Optional[float] = None
    reason: str
    timestamp: str


class BlobPayloadSchema(BaseModel):
    """Schema for raw JSON payloads persisted in storage/blobs/{memory_id}.json."""

    raw_text: str
    summary: Optional[str] = None
    embedding_model: str
    created_at: str


class VectorSearchResult(BaseModel):
    """Normalized result returned by VectorStore similarity queries."""

    memory_id: str
    distance: float
    similarity: float = Field(ge=-1.0, le=1.0)
    metadata: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Phase 3 API Request & Response Schemas
# ---------------------------------------------------------------------------


class TokenStatsSchema(BaseModel):
    """Per-turn token utilization and savings summary."""

    model_config = ConfigDict(from_attributes=True)

    prompt_tokens: int = Field(ge=0)
    response_tokens: int = Field(ge=0)
    total_turn_tokens: int = Field(ge=0)
    user_message_tokens: int = Field(ge=0)
    active_memory_tokens: int = Field(ge=0)
    hot_count: int = Field(ge=0)
    warm_count: int = Field(ge=0)
    cold_count: int = Field(ge=0)
    archive_count: int = Field(ge=0)
    token_budget: int = Field(ge=1)
    budget_utilization: float = Field(ge=0.0)
    full_history_tokens: int = Field(ge=0)
    tokens_saved: int = Field(ge=0)


class PageFaultSchema(BaseModel):
    """Metadata for a memory promoted via Semantic Page Fault retrieval."""

    model_config = ConfigDict(from_attributes=True)

    memory_id: str
    score: float
    breakdown: dict[str, float] = Field(default_factory=dict)
    similarity: float = Field(ge=-1.0, le=1.0)
    previous_tier: str
    new_tier: str
    raw_text: Optional[str] = None
    token_count: int = Field(ge=0)
    reason: str


class ChatRequest(BaseModel):
    """Request payload for POST /chat/message."""

    message: str = Field(..., min_length=1, description="User chat message.")
    branch_id: Optional[str] = Field(
        default=None,
        description="Optional target branch ID; defaults to the active branch.",
    )
    topic_label: Optional[str] = Field(
        default=None,
        description="Optional topic label attached to this turn's memory and commit.",
    )

    @field_validator("message")
    @classmethod
    def validate_non_blank_message(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("message must not be blank.")
        return stripped

    @field_validator("branch_id")
    @classmethod
    def validate_optional_branch_id(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            raise ValueError("branch_id must not be blank when provided.")
        return stripped


class ChatResponse(BaseModel):
    """Response payload for POST /chat/message with full transparency metadata."""

    turn: int = Field(ge=0)
    reply: str
    memory_id: str
    version_id: Optional[str] = None
    branch_id: str
    token_stats: TokenStatsSchema
    page_faults: list[PageFaultSchema] = Field(default_factory=list)
    decision_log: list[DecisionLogSchema] = Field(default_factory=list)


class MemoryStateItem(BaseModel):
    """Single memory entry returned by GET /memory/state."""

    memory_id: str
    tier: MemoryTier
    score: float
    topic: Optional[str] = None
    pinned: bool = False
    created_turn: int = Field(ge=0)
    last_access_turn: int = Field(ge=0)
    access_count: int = Field(ge=0)
    token_count: int = Field(ge=0)
    score_breakdown: dict[str, float] = Field(default_factory=dict)


class MemoryStateResponse(BaseModel):
    """Response payload for GET /memory/state."""

    memories: list[MemoryStateItem] = Field(default_factory=list)
    total_count: int = Field(ge=0)
    active_branch: str
    current_turn: int = Field(ge=0)
    counts_by_tier: dict[str, int] = Field(default_factory=dict)


class MemoryActionRequest(BaseModel):
    """Optional request body for manual memory control endpoints."""

    reason: Optional[str] = None


class MemoryActionResponse(BaseModel):
    """Response payload for pin, evict, and restore endpoints."""

    memory: MemorySchema
    decision: Optional[DecisionLogSchema] = None


class MemoryExpandResponse(BaseModel):
    """Response payload for GET /memory/{id}/expand."""

    memory_id: str
    tier: MemoryTier
    raw_text: str
    summary: Optional[str] = None
    token_count: int = Field(ge=0)


class VersionBranchRequest(BaseModel):
    """Request payload for POST /versions/{id}/branch."""

    new_branch_id: str = Field(..., min_length=1, description="Name of the new branch to create.")

    @field_validator("new_branch_id")
    @classmethod
    def validate_new_branch_id(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("new_branch_id must not be blank.")
        return stripped


class VersionManifestResponse(BaseModel):
    """Decoded commit manifest returned by version endpoints."""

    version_id: str
    parent_version: Optional[str] = None
    branch_id: str
    timestamp: str
    topic_label: Optional[str] = None
    active_memories: list[str] = Field(default_factory=list)
    warm_memories: list[str] = Field(default_factory=list)
    decision_log: list[VersionDecisionItem] = Field(default_factory=list)

    @classmethod
    def from_version_schema(cls, version: VersionSchema) -> "VersionManifestResponse":
        """Convert an ORM-backed ``VersionSchema`` into an API manifest response."""
        return cls(
            version_id=version.version_id,
            parent_version=version.parent_version,
            branch_id=version.branch_id,
            timestamp=version.timestamp,
            topic_label=version.topic_label,
            active_memories=version.active_memories,
            warm_memories=version.warm_memories,
            decision_log=[
                VersionDecisionItem.model_validate(item) for item in version.decision_log
            ],
        )


class VersionTimelineResponse(BaseModel):
    """Response payload for GET /versions."""

    branch_id: str
    head_version_id: Optional[str] = None
    versions: list[VersionManifestResponse] = Field(default_factory=list)
    branches: list[BranchInfo] = Field(default_factory=list)


class VersionRollbackResponse(BaseModel):
    """Response payload for POST /versions/{id}/rollback."""

    rolled_back_to: VersionManifestResponse
    active_branch: str
    memory_counts: dict[str, int] = Field(default_factory=dict)


class VersionBranchResponse(BaseModel):
    """Response payload for POST /versions/{id}/branch."""

    branch: BranchInfo
    forked_from_version: str


# ---------------------------------------------------------------------------
# Runtime Provider & Multi-Key Settings Schemas
# ---------------------------------------------------------------------------


class ActiveProviderTarget(BaseModel):
    """Identifies the active runtime provider or OpenAI-compatible profile."""

    provider_type: Literal["gemini", "openai_compatible"] = "gemini"
    profile_id: Optional[str] = None


class GeminiSettingsView(BaseModel):
    """Sanitized view of Gemini provider configuration (no raw API key)."""

    model: str
    embedding_model: str
    has_key: bool
    masked_key: Optional[str] = None


class OpenAIProfileView(BaseModel):
    """Sanitized view of an OpenAI-compatible provider profile."""

    id: str
    label: str
    base_url: str
    model: str
    embedding_model: str
    key_count: int = 0
    has_key: bool = False
    masked_keys: list[str] = Field(default_factory=list)


class ProvidersSettingsResponse(BaseModel):
    """Response payload for GET and POST /settings/providers."""

    active_target: ActiveProviderTarget
    active_provider: str
    has_gemini_key: bool
    has_openai_key: bool
    gemini: GeminiSettingsView
    openai_profiles: list[OpenAIProfileView] = Field(default_factory=list)


class GeminiConfigUpdate(BaseModel):
    """Partial update payload for Gemini provider configuration."""

    api_key: Optional[str] = None
    model: Optional[str] = None
    embedding_model: Optional[str] = None


class OpenAIProfileUpsert(BaseModel):
    """Create or update payload for an OpenAI-compatible profile."""

    id: Optional[str] = None
    label: str = Field(..., min_length=1)
    base_url: str = Field(default="https://api.openai.com/v1", min_length=1)
    model: str = Field(default="gpt-4o-mini", min_length=1)
    embedding_model: Optional[str] = None
    api_key: Optional[str] = None
    api_keys: Optional[list[str]] = None
    add_api_keys: Optional[list[str]] = None
    remove_key_indices: Optional[list[int]] = None

    @field_validator("label", "base_url", "model")
    @classmethod
    def validate_non_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Field must not be blank.")
        return stripped

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, value: str) -> str:
        normalized = value.strip().rstrip("/")
        if not (normalized.startswith("http://") or normalized.startswith("https://")):
            raise ValueError("base_url must start with 'http://' or 'https://'.")
        return normalized


class ProviderSettingsUpdateRequest(BaseModel):
    """Request payload for POST /settings/providers."""

    gemini: Optional[GeminiConfigUpdate] = None
    gemini_api_key: Optional[str] = None
    gemini_model: Optional[str] = None
    gemini_embedding_model: Optional[str] = None
    upsert_profile: Optional[OpenAIProfileUpsert] = None
    delete_profile_id: Optional[str] = None
    active_target: Optional[ActiveProviderTarget] = None
    active_provider_type: Optional[Literal["gemini", "openai_compatible"]] = None
    active_profile_id: Optional[str] = None


class ProviderTestRequest(BaseModel):
    """Request payload for POST /settings/providers/test."""

    provider_type: Optional[Literal["gemini", "openai_compatible"]] = None
    profile_id: Optional[str] = None
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    model: Optional[str] = None


class ProviderTestResponse(BaseModel):
    """Verification result returned by POST /settings/providers/test."""

    ok: bool
    provider_type: Literal["gemini", "openai_compatible"]
    profile_id: Optional[str] = None
    model: str
    detail: str
    token_count: Optional[int] = None
    latency_ms: Optional[float] = None
