"""SQLAlchemy ORM models for MemOS metadata, versions, and decision logs."""

from typing import Optional

from sqlalchemy import Boolean, Enum as SAEnum, Float, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from backend.models.schemas import DecisionAction, MemoryTier


class Base(DeclarativeBase):
    """Declarative base for all MemOS SQLAlchemy models."""


def _enum_values(enum_cls: type[MemoryTier] | type[DecisionAction]) -> list[str]:
    return [member.value for member in enum_cls]


class Memory(Base):
    """Metadata and lifecycle state for a single memory unit."""

    __tablename__ = "memories"

    memory_id: Mapped[str] = mapped_column(String, primary_key=True)
    created_turn: Mapped[int] = mapped_column(Integer, nullable=False)
    last_access_turn: Mapped[int] = mapped_column(Integer, nullable=False)
    access_count: Mapped[int] = mapped_column(Integer, default=0, server_default="0", nullable=False)
    tier: Mapped[str] = mapped_column(
        SAEnum(
            MemoryTier,
            name="memory_tier_enum",
            native_enum=False,
            create_constraint=True,
            length=16,
            validate_strings=True,
            values_callable=_enum_values,
        ),
        default=MemoryTier.HOT.value,
        nullable=False,
    )
    pinned: Mapped[bool] = mapped_column(Boolean, default=False, server_default="0", nullable=False)
    topic_label: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    token_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)


class Version(Base):
    """Git-style commit manifest capturing memory state at a point in time."""

    __tablename__ = "versions"

    version_id: Mapped[str] = mapped_column(String, primary_key=True)
    parent_version: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    branch_id: Mapped[str] = mapped_column(String, default="main", nullable=False)
    timestamp: Mapped[str] = mapped_column(String, nullable=False)
    topic_label: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    active_memories_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    warm_memories_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)
    decision_log_json: Mapped[str] = mapped_column(Text, default="[]", nullable=False)


class BranchState(Base):
    """Tracks the current head commit and active flag for each version branch."""

    __tablename__ = "branch_states"

    branch_id: Mapped[str] = mapped_column(String, primary_key=True)
    head_version_id: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=False, server_default="0", nullable=False)
    updated_at: Mapped[str] = mapped_column(String, nullable=False)


class DecisionLog(Base):
    """Audit trail of every memory management decision."""

    __tablename__ = "decision_log"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    turn: Mapped[int] = mapped_column(Integer, nullable=False)
    action: Mapped[str] = mapped_column(
        SAEnum(
            DecisionAction,
            name="decision_action_enum",
            native_enum=False,
            create_constraint=True,
            length=32,
            validate_strings=True,
            values_callable=_enum_values,
        ),
        nullable=False,
    )
    memory_id: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    reason: Mapped[str] = mapped_column(Text, nullable=False)
    timestamp: Mapped[str] = mapped_column(String, nullable=False)
