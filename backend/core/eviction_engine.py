"""Two-stage eviction & compression engine and manual memory lifecycle operations."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Optional

from sqlalchemy.orm import Session

from backend.config import (
    HOT_THRESHOLD,
    HYSTERESIS_BAND,
    WARM_THRESHOLD,
    ScoringWeights,
)
from backend.core.compressor import Compressor
from backend.core.decision_logger import DecisionLogger
from backend.core.memory_scorer import score_memory
from backend.models.orm import Memory
from backend.models.schemas import DecisionAction, DecisionLogSchema, MemoryTier
from backend.providers.base import ModelProvider
from backend.storage.blob_store import BlobStore
from backend.storage.vector_store import VectorStore


class PinnedBudgetExceededError(ValueError):
    """Raised when pinned memories alone (or pinned + mandatory tokens) exceed TOKEN_BUDGET."""


@dataclass
class EvictionResult:
    """Summary of all tier transitions performed during an eviction pass."""

    initial_tokens: int
    final_tokens: int
    compressed_ids: list[str] = field(default_factory=list)
    evicted_ids: list[str] = field(default_factory=list)
    skipped_hysteresis_ids: list[str] = field(default_factory=list)
    skipped_pinned_ids: list[str] = field(default_factory=list)
    decisions: list[DecisionLogSchema] = field(default_factory=list)


def _tier_str(tier: MemoryTier | str) -> str:
    return tier.value if isinstance(tier, MemoryTier) else str(tier)


def _within_hysteresis(score: float, threshold: float, band: float) -> bool:
    return round(abs(score - threshold), 9) < band


def _resolve_embedding(
    memory: Any,
    memory_embeddings: Optional[Mapping[str, Sequence[float]]],
    vector_store: Optional[VectorStore],
) -> Sequence[float]:
    mem_id = str(memory.memory_id)
    if memory_embeddings is not None and mem_id in memory_embeddings:
        return memory_embeddings[mem_id]

    direct = getattr(memory, "embedding", None)
    if direct is not None:
        return direct

    if vector_store is not None:
        record = vector_store.get_memory(mem_id)
        if record is not None and record.get("embedding") is not None:
            return record["embedding"]

    raise ValueError(
        f"No embedding found for active memory {mem_id!r}; pass memory_embeddings, "
        "attach memory.embedding, or provide vector_store."
    )


def _active_token_sum(memories: Sequence[Any]) -> int:
    active_tiers = {MemoryTier.HOT.value, MemoryTier.WARM.value}
    return sum(int(m.token_count) for m in memories if _tier_str(m.tier) in active_tiers)


def _sync_vector_tier(vector_store: Optional[VectorStore], memory_id: str, tier: MemoryTier) -> None:
    if vector_store is not None and vector_store.get_memory(memory_id) is not None:
        vector_store.update_tier(memory_id, tier)


def _apply_compress(
    memory: Any,
    score: float,
    breakdown: dict[str, float],
    compressor: Optional[Compressor],
    vector_store: Optional[VectorStore],
    logger: DecisionLogger,
    current_turn: int,
    reason: str,
    result: EvictionResult,
) -> None:
    if compressor is None:
        raise ValueError("compressor is required to compress HOT memories to WARM.")

    old_tokens = int(memory.token_count)
    comp = compressor.compress_with_stats(memory.memory_id)
    memory.tier = MemoryTier.WARM.value
    memory.token_count = comp.summary_tokens
    _sync_vector_tier(vector_store, str(memory.memory_id), MemoryTier.WARM)

    full_reason = (
        f"{reason} (reduced {old_tokens} -> {comp.summary_tokens} tokens; "
        f"recency={breakdown['recency']:.2f}, freq={breakdown['frequency']:.2f}, "
        f"relevance={breakdown['relevance']:.2f})"
    )
    entry = logger.log(
        action=DecisionAction.COMPRESS,
        memory_id=str(memory.memory_id),
        score=score,
        reason=full_reason,
        turn=current_turn,
    )
    result.compressed_ids.append(str(memory.memory_id))
    result.decisions.append(entry)


def _apply_evict(
    memory: Any,
    score: float,
    breakdown: dict[str, float],
    vector_store: Optional[VectorStore],
    logger: DecisionLogger,
    current_turn: int,
    reason: str,
    result: EvictionResult,
) -> None:
    old_tier = _tier_str(memory.tier)
    memory.tier = MemoryTier.COLD.value
    _sync_vector_tier(vector_store, str(memory.memory_id), MemoryTier.COLD)

    full_reason = (
        f"{reason} ({old_tier} -> COLD, freed {int(memory.token_count)} tokens; "
        f"recency={breakdown['recency']:.2f}, freq={breakdown['frequency']:.2f}, "
        f"relevance={breakdown['relevance']:.2f})"
    )
    entry = logger.log(
        action=DecisionAction.EVICT,
        memory_id=str(memory.memory_id),
        score=score,
        reason=full_reason,
        turn=current_turn,
    )
    result.evicted_ids.append(str(memory.memory_id))
    result.decisions.append(entry)


def run_eviction_pass(
    active_memories: Sequence[Any],
    new_memory_tokens: int,
    budget: int,
    logger: DecisionLogger,
    query_embedding: Sequence[float],
    current_turn: int,
    compressor: Optional[Compressor] = None,
    session: Optional[Session] = None,
    vector_store: Optional[VectorStore] = None,
    weights: Optional[ScoringWeights | Mapping[str, float]] = None,
    hot_threshold: float = HOT_THRESHOLD,
    warm_threshold: float = WARM_THRESHOLD,
    hysteresis_band: float = HYSTERESIS_BAND,
    memory_embeddings: Optional[Mapping[str, Sequence[float]]] = None,
) -> EvictionResult:
    """Enforce ``budget`` over active memories using two-stage hysteresis + hard pin skip."""
    if budget <= 0:
        raise ValueError(f"budget must be positive, got {budget}")

    active_tiers = {MemoryTier.HOT.value, MemoryTier.WARM.value}
    active_only = [m for m in active_memories if _tier_str(m.tier) in active_tiers]
    pinned_memories = [m for m in active_only if bool(m.pinned)]
    unpinned_memories = [m for m in active_only if not bool(m.pinned)]

    pinned_tokens = sum(int(m.token_count) for m in pinned_memories)
    if pinned_tokens > budget:
        raise PinnedBudgetExceededError(
            f"Pinned memories alone require {pinned_tokens} tokens, exceeding budget {budget}."
        )

    pending_tokens = max(0, int(new_memory_tokens))
    initial_tokens = _active_token_sum(active_only) + pending_tokens
    result = EvictionResult(
        initial_tokens=initial_tokens,
        final_tokens=initial_tokens,
        skipped_pinned_ids=[str(m.memory_id) for m in pinned_memories],
    )

    if initial_tokens <= budget:
        return result

    scored: list[tuple[float, int, str, Any, dict[str, float]]] = []
    for mem in unpinned_memories:
        emb = _resolve_embedding(mem, memory_embeddings, vector_store)
        score, breakdown = score_memory(
            memory=mem,
            query_embedding=query_embedding,
            current_turn=current_turn,
            weights=weights,
            memory_embedding=emb,
        )
        scored.append((score, int(mem.created_turn), str(mem.memory_id), mem, breakdown))

    # Ascending score order: lowest-scoring memories are compressed/evicted first.
    scored.sort(key=lambda item: (item[0], item[1], item[2]))

    def _current_tokens() -> int:
        return _active_token_sum(active_only) + pending_tokens

    # Stage 1: Threshold + Hysteresis pass
    for score, _, _, mem, breakdown in scored:
        if _current_tokens() <= budget:
            break

        tier = _tier_str(mem.tier)
        if score < warm_threshold:
            if _within_hysteresis(score, warm_threshold, hysteresis_band):
                if (
                    tier == MemoryTier.HOT.value
                    and score < hot_threshold
                    and not _within_hysteresis(score, hot_threshold, hysteresis_band)
                ):
                    _apply_compress(
                        memory=mem,
                        score=score,
                        breakdown=breakdown,
                        compressor=compressor,
                        vector_store=vector_store,
                        logger=logger,
                        current_turn=current_turn,
                        reason=(
                            f"Compressed HOT -> WARM: score {score:.3f} below HOT threshold "
                            f"{hot_threshold:.2f} (hysteresis held at WARM/COLD boundary)"
                        ),
                        result=result,
                    )
                else:
                    result.skipped_hysteresis_ids.append(str(mem.memory_id))
                continue

            _apply_evict(
                memory=mem,
                score=score,
                breakdown=breakdown,
                vector_store=vector_store,
                logger=logger,
                current_turn=current_turn,
                reason=(
                    f"Evicted due to low composite score {score:.3f} "
                    f"(< {warm_threshold:.2f} - {hysteresis_band:.2f})"
                ),
                result=result,
            )
        elif score < hot_threshold:
            if tier == MemoryTier.HOT.value:
                if _within_hysteresis(score, hot_threshold, hysteresis_band):
                    result.skipped_hysteresis_ids.append(str(mem.memory_id))
                    continue
                _apply_compress(
                    memory=mem,
                    score=score,
                    breakdown=breakdown,
                    compressor=compressor,
                    vector_store=vector_store,
                    logger=logger,
                    current_turn=current_turn,
                    reason=(
                        f"Compressed HOT -> WARM: score {score:.3f} below HOT threshold "
                        f"{hot_threshold:.2f}"
                    ),
                    result=result,
                )

    # Stage 2a: If still over budget, compress any remaining unpinned HOT memories
    if _current_tokens() > budget and compressor is not None:
        for score, _, _, mem, breakdown in scored:
            if _current_tokens() <= budget:
                break
            if _tier_str(mem.tier) == MemoryTier.HOT.value:
                _apply_compress(
                    memory=mem,
                    score=score,
                    breakdown=breakdown,
                    compressor=compressor,
                    vector_store=vector_store,
                    logger=logger,
                    current_turn=current_turn,
                    reason=(
                        f"Budget overflow compression: score {score:.3f}, compressed "
                        f"HOT -> WARM to fit within {budget} tokens"
                    ),
                    result=result,
                )

    # Stage 2b: If still over budget, evict remaining unpinned active memories (lowest score first)
    if _current_tokens() > budget:
        for score, _, _, mem, breakdown in scored:
            if _current_tokens() <= budget:
                break
            if _tier_str(mem.tier) in active_tiers:
                _apply_evict(
                    memory=mem,
                    score=score,
                    breakdown=breakdown,
                    vector_store=vector_store,
                    logger=logger,
                    current_turn=current_turn,
                    reason=(
                        f"Budget overflow eviction: score {score:.3f}, evicted "
                        f"to fit within {budget} tokens"
                    ),
                    result=result,
                )

    final_tokens = _current_tokens()
    result.final_tokens = final_tokens

    if session is not None and (result.compressed_ids or result.evicted_ids):
        session.flush()
        if logger.auto_commit:
            session.commit()

    if final_tokens > budget:
        raise PinnedBudgetExceededError(
            f"Cannot satisfy budget {budget}: pinned memories ({pinned_tokens} tokens) + "
            f"pending tokens ({pending_tokens}) require {final_tokens} tokens."
        )

    return result


# ---------------------------------------------------------------------------
# Manual / User-Control Memory Lifecycle Operations (logged via DecisionLogger)
# ---------------------------------------------------------------------------


def _require_memory(session: Session, memory_id: str) -> Memory:
    mem = session.get(Memory, memory_id)
    if mem is None:
        raise KeyError(f"Memory {memory_id!r} not found.")
    return mem


def pin_memory(
    session: Session,
    memory_id: str,
    turn: int,
    logger: DecisionLogger,
    reason: Optional[str] = None,
) -> Memory:
    """Pin a memory so it is protected from eviction and compression."""
    mem = _require_memory(session, memory_id)
    mem.pinned = True
    session.flush()
    if logger.auto_commit:
        session.commit()
    logger.log(
        action=DecisionAction.PIN,
        memory_id=memory_id,
        score=None,
        reason=reason or f"User pinned memory {memory_id} to protect from eviction.",
        turn=turn,
    )
    return mem


def unpin_memory(
    session: Session,
    memory_id: str,
    turn: int,
    logger: DecisionLogger,
    reason: Optional[str] = None,
) -> Memory:
    """Unpin a previously pinned memory so it participates in eviction normally."""
    mem = _require_memory(session, memory_id)
    mem.pinned = False
    session.flush()
    if logger.auto_commit:
        session.commit()
    logger.log(
        action=DecisionAction.UNPIN,
        memory_id=memory_id,
        score=None,
        reason=reason or f"User unpinned memory {memory_id}.",
        turn=turn,
    )
    return mem


def force_evict_memory(
    session: Session,
    memory_id: str,
    turn: int,
    logger: DecisionLogger,
    vector_store: Optional[VectorStore] = None,
    target_tier: MemoryTier = MemoryTier.COLD,
    reason: Optional[str] = None,
) -> Memory:
    """Manually force-evict a memory to COLD or ARCHIVE."""
    if target_tier not in (MemoryTier.COLD, MemoryTier.ARCHIVE):
        raise ValueError(f"force_evict target_tier must be COLD or ARCHIVE, got {target_tier}")
    mem = _require_memory(session, memory_id)
    old_tier = _tier_str(mem.tier)
    mem.tier = target_tier.value
    _sync_vector_tier(vector_store, memory_id, target_tier)
    session.flush()
    if logger.auto_commit:
        session.commit()
    logger.log(
        action=DecisionAction.FORCE_EVICT,
        memory_id=memory_id,
        score=None,
        reason=reason or f"User force-evicted memory {memory_id} from {old_tier} to {target_tier.value}.",
        turn=turn,
    )
    return mem


def restore_memory(
    session: Session,
    memory_id: str,
    turn: int,
    logger: DecisionLogger,
    blob_store: Optional[BlobStore] = None,
    provider: Optional[ModelProvider] = None,
    vector_store: Optional[VectorStore] = None,
    reason: Optional[str] = None,
) -> Memory:
    """Restore a COLD or ARCHIVE memory back into HOT active context."""
    mem = _require_memory(session, memory_id)
    old_tier = _tier_str(mem.tier)
    if blob_store is not None and provider is not None and blob_store.exists(memory_id):
        raw_text = blob_store.load(memory_id)["raw_text"]
        mem.token_count = provider.count_tokens(raw_text)
    mem.tier = MemoryTier.HOT.value
    mem.last_access_turn = int(turn)
    mem.access_count = int(mem.access_count) + 1
    _sync_vector_tier(vector_store, memory_id, MemoryTier.HOT)
    session.flush()
    if logger.auto_commit:
        session.commit()
    logger.log(
        action=DecisionAction.RESTORE,
        memory_id=memory_id,
        score=None,
        reason=reason or f"Restored memory {memory_id} from {old_tier} back to HOT.",
        turn=turn,
    )
    return mem


def expand_memory(
    session: Session,
    memory_id: str,
    turn: int,
    logger: DecisionLogger,
    blob_store: BlobStore,
    reason: Optional[str] = None,
) -> str:
    """Return verbatim ``raw_text`` for a memory (e.g. WARM) and log ``expand``."""
    _require_memory(session, memory_id)
    raw_text = blob_store.load(memory_id)["raw_text"]
    logger.log(
        action=DecisionAction.EXPAND,
        memory_id=memory_id,
        score=None,
        reason=reason or f"Expanded memory {memory_id} to inspect original verbatim text.",
        turn=turn,
    )
    return raw_text
