"""Git-style memory version control, lossless rollback, and branch isolation for MemOS."""

from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
from enum import Enum
import hashlib
import json
from typing import Any, Optional

from sqlalchemy import func, inspect, literal_column, select
from sqlalchemy.orm import Session, sessionmaker
import tiktoken

from backend.config import DEFAULT_SYSTEM_PROMPT, TOKEN_BUDGET
from backend.core.context_builder import (
    ContextBuildResult,
    ContextMemoryItem,
    format_context,
)
from backend.core.decision_logger import DecisionLogger
from backend.models.orm import BranchState, DecisionLog, Memory, Version
from backend.models.schemas import (
    BranchInfo,
    DecisionAction,
    DecisionLogSchema,
    MemoryTier,
    VersionDecisionItem,
    VersionSchema,
)
from backend.providers.base import ModelProvider
from backend.storage.blob_store import BlobStore
from backend.storage.db import SessionLocal, get_session
from backend.storage.vector_store import VectorStore

_UNSET = object()


class _FallbackTokenCounter:
    """Minimal tiktoken-compatible counter when no ModelProvider is attached."""

    def __init__(self, model_name: str = "gpt-4o-mini") -> None:
        self.chat_model_name = model_name

    def count_tokens(self, text: str, model: Optional[str] = None) -> int:
        if not text:
            return 0
        target = model or self.chat_model_name
        try:
            encoding = tiktoken.encoding_for_model(target)
        except KeyError:
            encoding = tiktoken.get_encoding("cl100k_base")
        return len(encoding.encode(text))


def _tier_str(tier: MemoryTier | str) -> str:
    return tier.value if isinstance(tier, MemoryTier) else str(tier)


def _dedupe_ids(ids: Sequence[str]) -> list[str]:
    return list(dict.fromkeys(str(item) for item in ids))


def _version_order_clauses(session: Session) -> tuple[Any, ...]:
    bind = session.get_bind()
    dialect_name = bind.dialect.name if bind is not None else ""
    if dialect_name == "sqlite":
        return (literal_column("rowid").asc(),)
    return (Version.timestamp.asc(),)


def _version_desc_clauses(session: Session) -> tuple[Any, ...]:
    bind = session.get_bind()
    dialect_name = bind.dialect.name if bind is not None else ""
    if dialect_name == "sqlite":
        return (literal_column("rowid").desc(),)
    return (Version.timestamp.desc(),)


def _has_branch_state_table(session: Session) -> bool:
    bind = session.get_bind()
    if bind is None:
        return False
    return bool(inspect(bind).has_table(BranchState.__tablename__))


def _normalize_decisions(
    decision_entries: Sequence[DecisionLogSchema | VersionDecisionItem | Mapping[str, Any] | Any],
) -> list[dict[str, Any]]:
    """Serialize decision entries into canonical ``{action, memory, reason, score}`` dicts."""
    normalized: list[dict[str, Any]] = []
    for entry in decision_entries:
        if isinstance(entry, Mapping):
            raw_action = entry.get("action", "")
            action_val = raw_action.value if isinstance(raw_action, Enum) else str(raw_action)
            memory_val = entry.get("memory") if "memory" in entry else entry.get("memory_id")
            reason_val = str(entry.get("reason", ""))
            score_raw = entry.get("score")
        else:
            raw_action = getattr(entry, "action", "")
            action_val = raw_action.value if isinstance(raw_action, Enum) else str(raw_action)
            if hasattr(entry, "memory"):
                memory_val = getattr(entry, "memory")
            else:
                memory_val = getattr(entry, "memory_id", None)
            reason_val = str(getattr(entry, "reason", ""))
            score_raw = getattr(entry, "score", None)

        normalized.append(
            {
                "action": action_val,
                "memory": None if memory_val is None else str(memory_val),
                "reason": reason_val,
                "score": None if score_raw is None else float(score_raw),
            }
        )
    return normalized


class VersionManager:
    """Manages Git-style snapshots, lossless rollback, and isolated branching."""

    def __init__(
        self,
        session: Optional[Session] = None,
        vector_store: Optional[VectorStore] = None,
        blob_store: Optional[BlobStore] = None,
        logger: Optional[DecisionLogger] = None,
        provider: Optional[ModelProvider] = None,
        session_factory: Optional[sessionmaker[Session]] = None,
        default_branch: str = "main",
        auto_commit: bool = True,
    ) -> None:
        if not default_branch or not default_branch.strip():
            raise ValueError("default_branch must be a non-empty string.")
        self._session = session
        self.vector_store = vector_store
        self.blob_store = blob_store
        self.logger = logger
        self.provider = provider
        self._session_factory = session_factory or SessionLocal
        self._default_branch = default_branch.strip()
        self._active_branch = self._default_branch
        self.auto_commit = auto_commit
        self._fallback_branch_heads: dict[str, Optional[str]] = {}
        self._token_counter = _FallbackTokenCounter()

    @contextmanager
    def _session_scope(self) -> Generator[tuple[Session, bool], None, None]:
        if self._session is not None:
            yield self._session, False
            return
        with get_session(self._session_factory) as owned_session:
            yield owned_session, True

    def _commit_if_needed(self, session: Session, is_owned: bool) -> None:
        session.flush()
        if not is_owned and self.auto_commit:
            session.commit()

    def _count_tokens(self, text: str) -> int:
        if self.provider is not None:
            return self.provider.count_tokens(text)
        return self._token_counter.count_tokens(text)

    def _read_active_branch(self, session: Session) -> str:
        if _has_branch_state_table(session):
            active_row = session.scalar(
                select(BranchState).where(BranchState.is_active.is_(True))
            )
            if active_row is not None:
                self._active_branch = active_row.branch_id
                return active_row.branch_id
        return self._active_branch

    @property
    def active_branch(self) -> str:
        """Return the currently active branch name (defaults to ``'main'``)."""
        with self._session_scope() as (db_session, _):
            return self._read_active_branch(db_session)

    @property
    def active_version_id(self) -> Optional[str]:
        """Return the head ``version_id`` of the currently active branch."""
        with self._session_scope() as (db_session, _):
            branch = self._read_active_branch(db_session)
            return self._resolve_head(db_session, branch)

    def _resolve_head(self, session: Session, branch_id: str) -> Optional[str]:
        if _has_branch_state_table(session):
            row = session.get(BranchState, branch_id)
            if row is not None:
                return row.head_version_id
        if branch_id in self._fallback_branch_heads:
            return self._fallback_branch_heads[branch_id]
        latest = session.scalar(
            select(Version.version_id)
            .where(Version.branch_id == branch_id)
            .order_by(*_version_desc_clauses(session))
            .limit(1)
        )
        return latest

    def get_head(self, branch_id: Optional[str] = None) -> Optional[str]:
        """Return the current head ``version_id`` for ``branch_id`` (or active branch)."""
        with self._session_scope() as (db_session, _):
            target_branch = (branch_id or self._read_active_branch(db_session)).strip()
            return self._resolve_head(db_session, target_branch)

    def _set_branch_head(
        self,
        session: Session,
        branch_id: str,
        head_version_id: Optional[str],
        *,
        make_active: bool,
        timestamp: str,
    ) -> None:
        self._fallback_branch_heads[branch_id] = head_version_id
        if make_active:
            self._active_branch = branch_id

        if not _has_branch_state_table(session):
            return

        if make_active:
            for existing in session.scalars(select(BranchState)).all():
                existing.is_active = existing.branch_id == branch_id

        row = session.get(BranchState, branch_id)
        if row is None:
            any_active = session.scalar(
                select(BranchState).where(BranchState.is_active.is_(True))
            )
            should_activate = make_active or (
                any_active is None and branch_id == self._active_branch
            )
            session.add(
                BranchState(
                    branch_id=branch_id,
                    head_version_id=head_version_id,
                    is_active=should_activate,
                    updated_at=timestamp,
                )
            )
        else:
            row.head_version_id = head_version_id
            if make_active:
                row.is_active = True
            row.updated_at = timestamp

    def infer_topic_label(
        self,
        active_ids: Sequence[str],
        session: Optional[Session] = None,
    ) -> Optional[str]:
        """Infer a representative topic label from the most recent active memory."""
        if not active_ids:
            return None

        def _lookup(db_session: Session) -> Optional[str]:
            rows = list(
                db_session.scalars(
                    select(Memory)
                    .where(Memory.memory_id.in_(list(active_ids)))
                    .order_by(Memory.created_turn.desc(), Memory.memory_id.asc())
                ).all()
            )
            for row in rows:
                if row.topic_label and row.topic_label.strip():
                    return row.topic_label.strip()
            return None

        if session is not None:
            return _lookup(session)
        with self._session_scope() as (db_session, _):
            return _lookup(db_session)

    @staticmethod
    def _generate_version_id(
        session: Session,
        branch_id: str,
        parent_version: Optional[str],
        timestamp: str,
        active_ids: list[str],
        warm_ids: list[str],
        decisions: list[dict[str, Any]],
    ) -> str:
        nonce = 0
        while True:
            payload = {
                "branch_id": branch_id,
                "parent_version": parent_version,
                "timestamp": timestamp,
                "active_memories": active_ids,
                "warm_memories": warm_ids,
                "decision_log": decisions,
                "nonce": nonce,
            }
            encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
            digest = hashlib.sha256(encoded).hexdigest()[:16]
            candidate = f"v-{digest}"
            if session.get(Version, candidate) is None:
                return candidate
            nonce += 1

    def commit_version(
        self,
        active_ids: Sequence[str],
        warm_ids: Sequence[str],
        decision_entries: Sequence[DecisionLogSchema | VersionDecisionItem | Mapping[str, Any]],
        branch_id: Optional[str] = None,
        parent_version: Any = _UNSET,
        topic_label: Optional[str] = None,
        timestamp: Optional[str] = None,
    ) -> str:
        """Create and persist a Git-style version manifest commit in SQLite."""
        with self._session_scope() as (db_session, is_owned):
            resolved_branch = (branch_id or self._read_active_branch(db_session)).strip()
            if not resolved_branch:
                raise ValueError("branch_id must be a non-empty string.")

            if parent_version is _UNSET:
                resolved_parent: Optional[str] = self._resolve_head(db_session, resolved_branch)
            else:
                resolved_parent = parent_version

            normalized_active = _dedupe_ids(active_ids)
            active_set = set(normalized_active)
            normalized_warm = [mid for mid in _dedupe_ids(warm_ids) if mid not in active_set]
            serialized_decisions = _normalize_decisions(decision_entries)
            resolved_timestamp = timestamp or datetime.now(timezone.utc).isoformat()
            resolved_topic = (
                topic_label
                if topic_label is not None
                else self.infer_topic_label(normalized_active, session=db_session)
            )

            version_id = self._generate_version_id(
                session=db_session,
                branch_id=resolved_branch,
                parent_version=resolved_parent,
                timestamp=resolved_timestamp,
                active_ids=normalized_active,
                warm_ids=normalized_warm,
                decisions=serialized_decisions,
            )

            record = Version(
                version_id=version_id,
                parent_version=resolved_parent,
                branch_id=resolved_branch,
                timestamp=resolved_timestamp,
                topic_label=resolved_topic,
                active_memories_json=json.dumps(normalized_active),
                warm_memories_json=json.dumps(normalized_warm),
                decision_log_json=json.dumps(serialized_decisions),
            )
            db_session.add(record)

            current_active = self._read_active_branch(db_session)
            self._set_branch_head(
                db_session,
                branch_id=resolved_branch,
                head_version_id=version_id,
                make_active=(resolved_branch == current_active),
                timestamp=resolved_timestamp,
            )
            self._commit_if_needed(db_session, is_owned)
            return version_id

    def get_version(self, version_id: str) -> Optional[VersionSchema]:
        """Retrieve a specific commit manifest by ``version_id``, or ``None``."""
        with self._session_scope() as (db_session, _):
            row = db_session.get(Version, version_id)
            if row is None:
                return None
            return VersionSchema.model_validate(row)

    def _require_version(self, session: Session, version_id: str) -> Version:
        row = session.get(Version, version_id)
        if row is None:
            raise KeyError(f"Version {version_id!r} not found.")
        return row

    def _collect_lineage_rows(self, session: Session, version_id: str) -> list[Version]:
        chain: list[Version] = []
        visited: set[str] = set()
        cursor_id: Optional[str] = version_id
        while cursor_id is not None:
            if cursor_id in visited:
                break
            visited.add(cursor_id)
            node = self._require_version(session, cursor_id)
            chain.append(node)
            cursor_id = node.parent_version
        chain.reverse()
        return chain

    def get_lineage(self, version_id: str) -> list[VersionSchema]:
        """Return the ancestor commit chain from root up to ``version_id``."""
        with self._session_scope() as (db_session, _):
            return [VersionSchema.model_validate(row) for row in self._collect_lineage_rows(db_session, version_id)]

    def get_branch_history(
        self,
        branch_id: Optional[str] = None,
        *,
        follow_head: bool = False,
        include_ancestors: bool = False,
    ) -> list[VersionSchema]:
        """Return the chronological commit timeline for ``branch_id``."""
        with self._session_scope() as (db_session, _):
            target_branch = (branch_id or self._read_active_branch(db_session)).strip()
            if follow_head or include_ancestors:
                head_id = self._resolve_head(db_session, target_branch)
                if head_id is None:
                    return []
                lineage = self._collect_lineage_rows(db_session, head_id)
                if not include_ancestors:
                    lineage = [row for row in lineage if row.branch_id == target_branch]
                return [VersionSchema.model_validate(row) for row in lineage]

            rows = db_session.scalars(
                select(Version)
                .where(Version.branch_id == target_branch)
                .order_by(*_version_order_clauses(db_session))
            ).all()
            return [VersionSchema.model_validate(row) for row in rows]

    def list_branches(self) -> list[BranchInfo]:
        """List all known branches with head commit, active status, and commit counts."""
        with self._session_scope() as (db_session, _):
            active_branch = self._read_active_branch(db_session)
            counts: dict[str, int] = dict(
                db_session.execute(
                    select(Version.branch_id, func.count(Version.version_id)).group_by(Version.branch_id)
                ).all()
            )
            branch_names: set[str] = set(counts.keys())
            branch_names.update(self._fallback_branch_heads.keys())
            if _has_branch_state_table(db_session):
                for state in db_session.scalars(select(BranchState)).all():
                    branch_names.add(state.branch_id)

            infos: list[BranchInfo] = []
            for name in sorted(branch_names):
                head_id = self._resolve_head(db_session, name)
                first_commit = db_session.scalar(
                    select(Version)
                    .where(Version.branch_id == name)
                    .order_by(*_version_order_clauses(db_session))
                    .limit(1)
                )
                parent_ver = first_commit.parent_version if first_commit is not None else head_id
                infos.append(
                    BranchInfo(
                        branch_id=name,
                        parent_version=parent_ver,
                        head_version_id=head_id,
                        is_active=(name == active_branch),
                        commit_count=int(counts.get(name, 0)),
                    )
                )
            return infos

    def _resolve_log_turn(self, session: Session, turn: Optional[int] = None) -> int:
        if turn is not None:
            return int(turn)
        if self.logger is not None:
            return int(self.logger.current_turn)
        max_log_turn = session.scalar(select(func.max(DecisionLog.turn)))
        if max_log_turn is not None:
            return int(max_log_turn)
        max_mem_turn = session.scalar(select(func.max(Memory.created_turn)))
        if max_mem_turn is not None:
            return int(max_mem_turn)
        return 0

    def _emit_audit_log(
        self,
        session: Session,
        action: DecisionAction,
        reason: str,
        turn: Optional[int],
    ) -> None:
        resolved_turn = self._resolve_log_turn(session, turn=turn)
        if self.logger is not None and self.logger._session is session:
            prev_auto = self.logger.auto_commit
            self.logger.auto_commit = False
            try:
                self.logger.log(
                    action=action,
                    memory_id=None,
                    score=None,
                    reason=reason,
                    turn=resolved_turn,
                )
            finally:
                self.logger.auto_commit = prev_auto
            return

        ephemeral_logger = DecisionLogger(
            session=session,
            current_turn=resolved_turn,
            auto_commit=False,
        )
        ephemeral_logger.log(
            action=action,
            memory_id=None,
            score=None,
            reason=reason,
            turn=resolved_turn,
        )

    def _sync_vector_tier(
        self,
        vector_store: Optional[VectorStore],
        memory_id: str,
        target_tier: MemoryTier,
    ) -> None:
        if vector_store is None:
            return
        existing = vector_store.get_memory(memory_id)
        if existing is None:
            return
        current_meta_tier = (existing.get("metadata") or {}).get("tier")
        if current_meta_tier != target_tier.value:
            vector_store.update_tier(memory_id, target_tier)

    def _apply_version_state(
        self,
        session: Session,
        target: Version,
        vector_store: Optional[VectorStore],
    ) -> tuple[list[str], list[str]]:
        """Update SQLite ``memories`` and ChromaDB ``VectorStore`` to match ``target``."""
        active_ids = _dedupe_ids(json.loads(target.active_memories_json or "[]"))
        warm_ids = _dedupe_ids(json.loads(target.warm_memories_json or "[]"))
        active_set = set(active_ids)
        warm_set = set(warm_ids) - active_set

        # Memories that existed along target's ancestry (or pre-dated target before a
        # descendant commit touched them) belong to this timeline as COLD when not active;
        # memories from future turns or sibling branches become ARCHIVE so Semantic Page
        # Fault retrieval never leaks future or child-branch context.
        lineage_rows = self._collect_lineage_rows(session, target.version_id)
        lineage_ids = {node.version_id for node in lineage_rows}
        lineage_memory_ids: set[str] = set()
        for node in lineage_rows:
            lineage_memory_ids.update(json.loads(node.active_memories_json or "[]"))
            lineage_memory_ids.update(json.loads(node.warm_memories_json or "[]"))

        all_rows = list(session.scalars(select(Version)).all())
        children_by_parent: dict[Optional[str], list[str]] = {}
        for row in all_rows:
            children_by_parent.setdefault(row.parent_version, []).append(row.version_id)

        descendant_ids: set[str] = set()
        queue = list(children_by_parent.get(target.version_id, []))
        while queue:
            vid = queue.pop(0)
            if vid in descendant_ids:
                continue
            descendant_ids.add(vid)
            queue.extend(children_by_parent.get(vid, []))

        sibling_memory_ids: set[str] = set()
        descendant_memory_ids: set[str] = set()
        for row in all_rows:
            row_mids = set(json.loads(row.active_memories_json or "[]")) | set(
                json.loads(row.warm_memories_json or "[]")
            )
            if row.version_id in descendant_ids:
                descendant_memory_ids.update(row_mids)
            elif row.version_id not in lineage_ids:
                sibling_memory_ids.update(row_mids)

        resolved_vs = vector_store or self.vector_store
        all_memories = session.scalars(select(Memory)).all()
        max_lineage_turn = max(
            (int(m.created_turn) for m in all_memories if m.memory_id in lineage_memory_ids),
            default=0,
        )

        for mem in all_memories:
            mid = mem.memory_id
            if mid in active_set:
                target_tier = MemoryTier.HOT
                if self.blob_store is not None and self.blob_store.exists(mid):
                    raw_text = self.blob_store.load(mid).get("raw_text") or ""
                    mem.token_count = self._count_tokens(raw_text)
            elif mid in warm_set:
                target_tier = MemoryTier.WARM
                if self.blob_store is not None and self.blob_store.exists(mid):
                    blob = self.blob_store.load(mid)
                    summary_text = blob.get("summary") or blob.get("raw_text") or ""
                    mem.token_count = self._count_tokens(summary_text)
            elif mid in lineage_memory_ids:
                target_tier = MemoryTier.COLD
            elif mid in sibling_memory_ids:
                target_tier = MemoryTier.ARCHIVE
            elif mid in descendant_memory_ids:
                # Existed as COLD before target if created prior to target's timestamp/turn.
                existed_before_target = False
                if self.blob_store is not None and self.blob_store.exists(mid):
                    created_at = self.blob_store.load(mid).get("created_at")
                    if created_at and created_at <= target.timestamp:
                        existed_before_target = True
                elif int(mem.created_turn) <= max_lineage_turn:
                    existed_before_target = True
                target_tier = MemoryTier.COLD if existed_before_target else MemoryTier.ARCHIVE
            else:
                target_tier = (
                    MemoryTier.ARCHIVE
                    if _tier_str(mem.tier) == MemoryTier.ARCHIVE.value
                    else MemoryTier.COLD
                )

            mem.tier = target_tier.value
            self._sync_vector_tier(resolved_vs, mid, target_tier)

        return active_ids, warm_ids

    def rollback_to_version(
        self,
        version_id: str,
        branch_id: Optional[str] = None,
        vector_store: Optional[VectorStore] = None,
        turn: Optional[int] = None,
    ) -> VersionSchema:
        """Restore SQLite ``memories`` and ChromaDB ``VectorStore`` to ``version_id``."""
        with self._session_scope() as (db_session, is_owned):
            target = self._require_version(db_session, version_id)
            active_ids, warm_ids = self._apply_version_state(
                db_session,
                target=target,
                vector_store=vector_store,
            )

            target_branch = (
                branch_id.strip()
                if branch_id is not None and branch_id.strip()
                else target.branch_id
            )
            now_iso = datetime.now(timezone.utc).isoformat()
            self._set_branch_head(
                db_session,
                branch_id=target_branch,
                head_version_id=version_id,
                make_active=True,
                timestamp=now_iso,
            )

            self._emit_audit_log(
                db_session,
                action=DecisionAction.ROLLBACK,
                reason=(
                    f"Rolled back branch '{target_branch}' to version {version_id} "
                    f"({len(active_ids)} HOT, {len(warm_ids)} WARM)."
                ),
                turn=turn,
            )
            self._commit_if_needed(db_session, is_owned)
            return VersionSchema.model_validate(target)

    def branch_from_version(
        self,
        version_id: str,
        new_branch_id: str,
        vector_store: Optional[VectorStore] = None,
        turn: Optional[int] = None,
    ) -> BranchInfo:
        """Fork an independent branch starting at ``version_id`` and switch to it."""
        if not new_branch_id or not new_branch_id.strip():
            raise ValueError("new_branch_id must be a non-empty string.")
        resolved_new_branch = new_branch_id.strip()

        with self._session_scope() as (db_session, is_owned):
            target = self._require_version(db_session, version_id)

            existing_commit = db_session.scalar(
                select(Version.version_id)
                .where(Version.branch_id == resolved_new_branch)
                .limit(1)
            )
            existing_state = (
                db_session.get(BranchState, resolved_new_branch)
                if _has_branch_state_table(db_session)
                else None
            )
            if (
                existing_commit is not None
                or existing_state is not None
                or resolved_new_branch in self._fallback_branch_heads
            ):
                raise ValueError(f"Branch {resolved_new_branch!r} already exists.")

            self._apply_version_state(
                db_session,
                target=target,
                vector_store=vector_store,
            )

            now_iso = datetime.now(timezone.utc).isoformat()
            self._set_branch_head(
                db_session,
                branch_id=resolved_new_branch,
                head_version_id=version_id,
                make_active=True,
                timestamp=now_iso,
            )

            self._emit_audit_log(
                db_session,
                action=DecisionAction.BRANCH,
                reason=(
                    f"Created branch '{resolved_new_branch}' from version {version_id} "
                    f"(origin branch '{target.branch_id}')."
                ),
                turn=turn,
            )
            self._commit_if_needed(db_session, is_owned)

            return BranchInfo(
                branch_id=resolved_new_branch,
                parent_version=version_id,
                head_version_id=version_id,
                is_active=True,
                commit_count=0,
            )

    def switch_branch(
        self,
        branch_id: str,
        vector_store: Optional[VectorStore] = None,
    ) -> Optional[str]:
        """Switch the active branch to ``branch_id`` and sync memory state to its head."""
        if not branch_id or not branch_id.strip():
            raise ValueError("branch_id must be a non-empty string.")
        target_branch = branch_id.strip()

        with self._session_scope() as (db_session, is_owned):
            known_commit = db_session.scalar(
                select(Version.version_id).where(Version.branch_id == target_branch).limit(1)
            )
            known_state = (
                db_session.get(BranchState, target_branch)
                if _has_branch_state_table(db_session)
                else None
            )
            if (
                known_commit is None
                and known_state is None
                and target_branch not in self._fallback_branch_heads
                and target_branch != self._default_branch
            ):
                raise KeyError(f"Branch {target_branch!r} not found.")

            head_id = self._resolve_head(db_session, target_branch)
            if head_id is not None:
                head_row = self._require_version(db_session, head_id)
                self._apply_version_state(
                    db_session,
                    target=head_row,
                    vector_store=vector_store,
                )

            now_iso = datetime.now(timezone.utc).isoformat()
            self._set_branch_head(
                db_session,
                branch_id=target_branch,
                head_version_id=head_id,
                make_active=True,
                timestamp=now_iso,
            )
            self._commit_if_needed(db_session, is_owned)
            return head_id

    def reconstruct_context(
        self,
        version_id: str,
        user_message: str = "",
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        provider: Optional[ModelProvider] = None,
        token_budget: Optional[int] = None,
    ) -> ContextBuildResult:
        """Reconstruct prompt context directly from a version manifest and BlobStore."""
        if self.blob_store is None:
            raise ValueError("blob_store is required to reconstruct context from a version manifest.")

        with self._session_scope() as (db_session, _):
            target = self._require_version(db_session, version_id)
            active_ids = _dedupe_ids(json.loads(target.active_memories_json or "[]"))
            warm_ids = _dedupe_ids(json.loads(target.warm_memories_json or "[]"))

            hot_items: list[ContextMemoryItem] = []
            for mid in active_ids:
                blob = self.blob_store.load(mid)
                mem = db_session.get(Memory, mid)
                hot_items.append(
                    ContextMemoryItem(
                        memory_id=mid,
                        text=blob.get("raw_text") or "",
                        relevance=0.0,
                        created_turn=int(mem.created_turn) if mem is not None else 0,
                    )
                )

            warm_items: list[ContextMemoryItem] = []
            for mid in warm_ids:
                if mid in active_ids:
                    continue
                blob = self.blob_store.load(mid)
                mem = db_session.get(Memory, mid)
                warm_items.append(
                    ContextMemoryItem(
                        memory_id=mid,
                        text=blob.get("summary") or blob.get("raw_text") or "",
                        relevance=0.0,
                        created_turn=int(mem.created_turn) if mem is not None else 0,
                    )
                )

            counter = provider or self.provider or self._token_counter
            result = format_context(
                system_prompt=system_prompt,
                hot_memories=hot_items,
                warm_memories=warm_items,
                paged_in_memories=[],
                user_message=user_message,
                provider=counter,  # type: ignore[arg-type]
            )
            if token_budget is not None and result.token_count > token_budget:
                raise AssertionError(
                    f"Reconstructed context ({result.token_count} tokens) exceeds budget ({token_budget})."
                )
            return result
