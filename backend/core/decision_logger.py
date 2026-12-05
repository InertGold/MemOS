"""Persistent audit logger for all MemOS memory lifecycle decisions."""

from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from backend.models.orm import DecisionLog
from backend.models.schemas import DecisionAction, DecisionLogSchema
from backend.storage.db import SessionLocal, get_session


class DecisionLogger:
    """Writes every memory management operation to the ``decision_log`` table."""

    def __init__(
        self,
        session: Optional[Session] = None,
        session_factory: Optional[sessionmaker[Session]] = None,
        current_turn: int = 0,
        auto_commit: bool = True,
    ) -> None:
        self._session = session
        self._session_factory = session_factory or SessionLocal
        self.current_turn = int(current_turn)
        self.auto_commit = auto_commit
        self._buffer: list[DecisionLogSchema] = []

    def set_turn(self, turn: int) -> None:
        """Update the default turn number used when ``turn`` is omitted in ``log()``."""
        if turn < 0:
            raise ValueError(f"turn must be non-negative, got {turn}")
        self.current_turn = int(turn)

    def log(
        self,
        action: DecisionAction | str,
        memory_id: Optional[str] = None,
        score: Optional[float] = None,
        reason: str = "",
        turn: Optional[int] = None,
        timestamp: Optional[str] = None,
    ) -> DecisionLogSchema:
        """Persist a single decision entry to ``decision_log`` and return its schema."""
        resolved_action = action if isinstance(action, DecisionAction) else DecisionAction(action)
        resolved_turn = self.current_turn if turn is None else int(turn)
        if resolved_turn < 0:
            raise ValueError(f"turn must be non-negative, got {resolved_turn}")

        reason_text = reason.strip()
        if not reason_text:
            raise ValueError("Decision log reason must be a non-empty plain-English explanation.")

        resolved_score = None if score is None else float(score)
        resolved_timestamp = timestamp or datetime.now(timezone.utc).isoformat()

        record = DecisionLog(
            turn=resolved_turn,
            action=resolved_action.value,
            memory_id=memory_id,
            score=resolved_score,
            reason=reason_text,
            timestamp=resolved_timestamp,
        )

        if self._session is not None:
            self._session.add(record)
            self._session.flush()
            if self.auto_commit:
                self._session.commit()
            self._session.refresh(record)
            entry = DecisionLogSchema.model_validate(record)
        else:
            with get_session(self._session_factory) as db_session:
                db_session.add(record)
                db_session.flush()
                db_session.refresh(record)
                entry = DecisionLogSchema.model_validate(record)

        self._buffer.append(entry)
        return entry

    @property
    def buffer(self) -> list[DecisionLogSchema]:
        """Return entries emitted during this logger instance's lifetime."""
        return list(self._buffer)

    def clear_buffer(self) -> None:
        """Clear the in-memory session entry buffer without affecting SQLite."""
        self._buffer.clear()

    def get_logs(
        self,
        turn: Optional[int] = None,
        action: Optional[DecisionAction | str] = None,
        memory_id: Optional[str] = None,
    ) -> list[DecisionLogSchema]:
        """Query persisted decision log entries from SQLite."""
        stmt = select(DecisionLog).order_by(DecisionLog.id.asc())
        if turn is not None:
            stmt = stmt.where(DecisionLog.turn == int(turn))
        if action is not None:
            resolved_action = action if isinstance(action, DecisionAction) else DecisionAction(action)
            stmt = stmt.where(DecisionLog.action == resolved_action.value)
        if memory_id is not None:
            stmt = stmt.where(DecisionLog.memory_id == memory_id)

        if self._session is not None:
            rows = self._session.scalars(stmt).all()
            return [DecisionLogSchema.model_validate(row) for row in rows]

        with get_session(self._session_factory) as db_session:
            rows = db_session.scalars(stmt).all()
            return [DecisionLogSchema.model_validate(row) for row in rows]
