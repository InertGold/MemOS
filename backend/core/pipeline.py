"""End-to-end turn pipeline orchestrating Steps 1-8 including Phase 2 version commits."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.config import (
    COMPRESSION_RATIO_TARGET,
    DEFAULT_SYSTEM_PROMPT,
    HOT_THRESHOLD,
    HYSTERESIS_BAND,
    RETRIEVAL_THRESHOLD,
    TOKEN_BUDGET,
    TOP_K,
    WARM_THRESHOLD,
    ScoringWeights,
)
from backend.core.compressor import Compressor
from backend.core.context_builder import (
    ContextBuildResult,
    ContextMemoryItem,
    build_context,
    format_context,
)
from backend.core.decision_logger import DecisionLogger
from backend.core.eviction_engine import (
    EvictionResult,
    PinnedBudgetExceededError,
    run_eviction_pass,
)
from backend.core.memory_scorer import score_memory
from backend.core.retriever import PageFaultResult, check_page_fault
from backend.core.version_manager import VersionManager
from backend.models.orm import Memory
from backend.models.schemas import DecisionLogSchema, MemorySchema, MemoryTier
from backend.providers.base import ModelProvider
from backend.storage.blob_store import BlobStore
from backend.storage.vector_store import VectorStore

# Conservative token reserve for section headers + bullet prefixes per active memory.
_SECTION_HEADER_RESERVE = 24
_PER_MEMORY_FORMAT_RESERVE = 3


@dataclass(frozen=True)
class TokenStats:
    """Per-turn token utilization and savings summary."""

    prompt_tokens: int
    response_tokens: int
    total_turn_tokens: int
    user_message_tokens: int
    active_memory_tokens: int
    hot_count: int
    warm_count: int
    cold_count: int
    archive_count: int
    token_budget: int
    budget_utilization: float
    full_history_tokens: int
    tokens_saved: int


@dataclass(frozen=True)
class TurnResult:
    """Complete output returned by :func:`process_turn`."""

    turn: int
    response: str
    memory_id: str
    assembled_prompt: str
    token_stats: TokenStats
    page_faults: list[PageFaultResult]
    eviction_result: EvictionResult
    decision_log: list[DecisionLogSchema]
    memory_state: list[MemorySchema]
    version_id: Optional[str] = None


def _tier_str(tier: MemoryTier | str) -> str:
    return tier.value if isinstance(tier, MemoryTier) else str(tier)


def _compute_relevance_for_memory(
    memory: Memory,
    query_embedding: list[float],
    turn: int,
    vector_store: VectorStore,
    weights: Optional[ScoringWeights | Mapping[str, float]],
) -> float:
    record = vector_store.get_memory(memory.memory_id)
    if record is None or record.get("embedding") is None:
        return 0.0
    _, breakdown = score_memory(
        memory=memory,
        query_embedding=query_embedding,
        current_turn=turn,
        weights=weights,
        memory_embedding=record["embedding"],
    )
    return breakdown["relevance"]


def _build_context_items(
    memories: list[Memory],
    paged_in_ids: set[str],
    query_embedding: list[float],
    turn: int,
    blob_store: BlobStore,
    vector_store: VectorStore,
    weights: Optional[ScoringWeights | Mapping[str, float]],
) -> tuple[list[ContextMemoryItem], list[ContextMemoryItem]]:
    hot_items: list[ContextMemoryItem] = []
    warm_items: list[ContextMemoryItem] = []

    for mem in memories:
        if mem.memory_id in paged_in_ids:
            continue
        blob = blob_store.load(mem.memory_id)
        relevance = _compute_relevance_for_memory(mem, query_embedding, turn, vector_store, weights)
        tier_val = _tier_str(mem.tier)
        if tier_val == MemoryTier.HOT.value:
            hot_items.append(
                ContextMemoryItem(
                    memory_id=mem.memory_id,
                    text=blob["raw_text"] or "",
                    relevance=relevance,
                    created_turn=int(mem.created_turn),
                )
            )
        elif tier_val == MemoryTier.WARM.value:
            summary_text = blob.get("summary") or blob["raw_text"] or ""
            warm_items.append(
                ContextMemoryItem(
                    memory_id=mem.memory_id,
                    text=summary_text,
                    relevance=relevance,
                    created_turn=int(mem.created_turn),
                )
            )
    return hot_items, warm_items


def _estimate_fixed_prompt_tokens(
    system_prompt: str,
    paged_in_items: list[ContextMemoryItem],
    user_message: str,
    active_count: int,
    provider: ModelProvider,
) -> int:
    fixed_preview = format_context(
        system_prompt=system_prompt,
        hot_memories=[],
        warm_memories=[],
        paged_in_memories=paged_in_items,
        user_message=user_message,
        provider=provider,
    )
    header_reserve = _SECTION_HEADER_RESERVE if active_count > 0 else 0
    return fixed_preview.token_count + header_reserve + (active_count * _PER_MEMORY_FORMAT_RESERVE)


def process_turn(
    user_message: str,
    turn: int,
    provider: ModelProvider,
    session: Session,
    vector_store: VectorStore,
    blob_store: BlobStore,
    logger: Optional[DecisionLogger] = None,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    token_budget: int = TOKEN_BUDGET,
    weights: Optional[ScoringWeights | Mapping[str, float]] = None,
    top_k: int = TOP_K,
    retrieval_threshold: float = RETRIEVAL_THRESHOLD,
    hot_threshold: float = HOT_THRESHOLD,
    warm_threshold: float = WARM_THRESHOLD,
    hysteresis_band: float = HYSTERESIS_BAND,
    compression_ratio_target: float = COMPRESSION_RATIO_TARGET,
    topic_label: Optional[str] = None,
    version_hook: Optional[Callable[[dict[str, Any]], Optional[str]]] = None,
    version_manager: Optional[VersionManager] = None,
    branch_id: Optional[str] = None,
) -> TurnResult:
    """Execute the full Step 1-8 turn pipeline including Step 7 version commit."""
    if not user_message or not user_message.strip():
        raise ValueError("user_message must be non-empty.")
    if turn < 0:
        raise ValueError(f"turn must be non-negative, got {turn}")

    active_logger = logger or DecisionLogger(session=session, current_turn=turn)
    active_logger.set_turn(turn)
    start_buffer_idx = len(active_logger.buffer)

    # Step 2 (Intake): count tokens and embed incoming query
    user_message_tokens = provider.count_tokens(user_message)
    query_embedding = list(provider.get_embedding(user_message))

    active_tiers = (MemoryTier.HOT.value, MemoryTier.WARM.value)
    existing_active: list[Memory] = list(
        session.scalars(
            select(Memory)
            .where(Memory.tier.in_(active_tiers))
            .order_by(Memory.created_turn.asc(), Memory.memory_id.asc())
        ).all()
    )
    active_ids = [m.memory_id for m in existing_active]

    # Step 3 (Retrieval Pass): Semantic Page Fault check on non-active memories
    page_faults = check_page_fault(
        query=user_message,
        query_embedding=query_embedding,
        current_turn=turn,
        active_ids=active_ids,
        vector_store=vector_store,
        session=session,
        logger=active_logger,
        blob_store=blob_store,
        provider=provider,
        weights=weights,
        top_k=top_k,
        retrieval_threshold=retrieval_threshold,
    )
    paged_in_ids = {pf.memory_id for pf in page_faults}

    paged_in_items: list[ContextMemoryItem] = []
    for pf in page_faults:
        text = pf.raw_text
        if text is None and blob_store.exists(pf.memory_id):
            text = blob_store.load(pf.memory_id)["raw_text"]
        mem_row = session.get(Memory, pf.memory_id)
        paged_in_items.append(
            ContextMemoryItem(
                memory_id=pf.memory_id,
                text=text or "",
                relevance=pf.similarity,
                created_turn=int(mem_row.created_turn) if mem_row else turn,
            )
        )

    # Step 4 (Eviction & Compression Pass) on prior active memories
    compressor = Compressor(
        provider=provider,
        blob_store=blob_store,
        compression_ratio_target=compression_ratio_target,
    )
    fixed_tokens = _estimate_fixed_prompt_tokens(
        system_prompt=system_prompt,
        paged_in_items=paged_in_items,
        user_message=user_message,
        active_count=len(existing_active),
        provider=provider,
    )
    eviction_result = run_eviction_pass(
        active_memories=existing_active,
        new_memory_tokens=fixed_tokens,
        budget=token_budget,
        logger=active_logger,
        query_embedding=query_embedding,
        current_turn=turn,
        compressor=compressor,
        session=session,
        vector_store=vector_store,
        weights=weights,
        hot_threshold=hot_threshold,
        warm_threshold=warm_threshold,
        hysteresis_band=hysteresis_band,
    )

    # Step 5 (Context Assembly) with BPE boundary safeguard
    while True:
        remaining_active = [
            m for m in existing_active if m.tier in active_tiers and m.memory_id not in paged_in_ids
        ]
        hot_items, warm_items = _build_context_items(
            memories=remaining_active,
            paged_in_ids=paged_in_ids,
            query_embedding=query_embedding,
            turn=turn,
            blob_store=blob_store,
            vector_store=vector_store,
            weights=weights,
        )
        preview: ContextBuildResult = format_context(
            system_prompt=system_prompt,
            hot_memories=hot_items,
            warm_memories=warm_items,
            paged_in_memories=paged_in_items,
            user_message=user_message,
            provider=provider,
        )
        if preview.token_count <= token_budget:
            break

        unpinned_remaining = [m for m in remaining_active if not bool(m.pinned)]
        if not unpinned_remaining:
            if paged_in_items:
                # Compress or shed lowest-scoring paged-in item when budget cannot hold all page faults
                lowest_pf = min(paged_in_items, key=lambda item: (item.relevance, item.created_turn, item.memory_id))
                pf_mem = session.get(Memory, lowest_pf.memory_id)
                if pf_mem is not None and not bool(pf_mem.pinned):
                    if pf_mem.tier == MemoryTier.HOT.value:
                        comp = compressor.compress_with_stats(pf_mem.memory_id)
                        pf_mem.tier = MemoryTier.WARM.value
                        pf_mem.token_count = comp.summary_tokens
                        vector_store.update_tier(pf_mem.memory_id, MemoryTier.WARM)
                        active_logger.log(
                            action="compress",
                            memory_id=pf_mem.memory_id,
                            score=lowest_pf.relevance,
                            reason=(
                                f"Budget overflow on page-in: compressed {pf_mem.memory_id} "
                                f"to WARM summary ({comp.summary_tokens} tokens)"
                            ),
                            turn=turn,
                        )
                        paged_in_items = [
                            ContextMemoryItem(
                                memory_id=it.memory_id,
                                text=comp.summary if it.memory_id == pf_mem.memory_id else it.text,
                                relevance=it.relevance,
                                created_turn=it.created_turn,
                            )
                            for it in paged_in_items
                        ]
                        session.commit()
                        continue
                    elif len(paged_in_items) > 1:
                        pf_mem.tier = MemoryTier.COLD.value
                        vector_store.update_tier(pf_mem.memory_id, MemoryTier.COLD)
                        active_logger.log(
                            action="evict",
                            memory_id=pf_mem.memory_id,
                            score=lowest_pf.relevance,
                            reason=(
                                f"Budget overflow on page-in: returned {pf_mem.memory_id} "
                                f"to COLD to fit within {token_budget} tokens"
                            ),
                            turn=turn,
                        )
                        paged_in_items = [it for it in paged_in_items if it.memory_id != pf_mem.memory_id]
                        paged_in_ids.discard(pf_mem.memory_id)
                        session.commit()
                        continue
            raise PinnedBudgetExceededError(
                f"Assembled prompt ({preview.token_count} tokens) exceeds TOKEN_BUDGET "
                f"({token_budget}) with no unpinned active memories left to evict."
            )
        current_active_sum = sum(int(m.token_count) for m in remaining_active)
        overshoot = preview.token_count - token_budget
        # Ensure new_memory_tokens exceeds (token_budget - current_active_sum) so eviction makes progress
        fixed_tokens = max(
            fixed_tokens + overshoot + 4,
            (preview.token_count - current_active_sum) + 4,
        )
        extra_eviction = run_eviction_pass(
            active_memories=remaining_active,
            new_memory_tokens=fixed_tokens,
            budget=token_budget,
            logger=active_logger,
            query_embedding=query_embedding,
            current_turn=turn,
            compressor=compressor,
            session=session,
            vector_store=vector_store,
            weights=weights,
            hot_threshold=hot_threshold,
            warm_threshold=warm_threshold,
            hysteresis_band=hysteresis_band,
        )
        eviction_result.compressed_ids.extend(extra_eviction.compressed_ids)
        eviction_result.evicted_ids.extend(extra_eviction.evicted_ids)
        eviction_result.decisions.extend(extra_eviction.decisions)
        eviction_result.final_tokens = extra_eviction.final_tokens

    context = build_context(
        system_prompt=system_prompt,
        hot_memories=hot_items,
        warm_memories=warm_items,
        paged_in_memories=paged_in_items,
        user_message=user_message,
        provider=provider,
        token_budget=token_budget,
    )

    # Step 6 (LLM Call) & Turn Memory Persistence (one unit per user+assistant turn pair)
    assistant_response = provider.generate(context.messages)
    response_tokens = provider.count_tokens(assistant_response)

    turn_text = f"User: {user_message}\nAssistant: {assistant_response}"
    memory_id = BlobStore.compute_memory_id(turn_text)
    turn_tokens = provider.count_tokens(turn_text)

    existing_row = session.get(Memory, memory_id)
    if existing_row is None:
        turn_embedding = list(provider.get_embedding(turn_text))
        blob_store.save(
            memory_id=memory_id,
            raw_text=turn_text,
            embedding_model=provider.embedding_model_name,
        )
        new_row = Memory(
            memory_id=memory_id,
            created_turn=turn,
            last_access_turn=turn,
            access_count=1,
            tier=MemoryTier.HOT.value,
            pinned=False,
            topic_label=topic_label,
            token_count=turn_tokens,
        )
        session.add(new_row)
        vector_store.upsert_memory(
            memory_id=memory_id,
            embedding=turn_embedding,
            tier=MemoryTier.HOT,
            created_turn=turn,
            raw_text=turn_text,
        )
    else:
        existing_row.last_access_turn = turn
        existing_row.access_count = int(existing_row.access_count) + 1
        existing_row.tier = MemoryTier.HOT.value
        existing_row.token_count = turn_tokens
        if topic_label is not None:
            existing_row.topic_label = topic_label
        vector_store.update_tier(memory_id, MemoryTier.HOT)

    session.commit()

    all_memories = list(
        session.scalars(
            select(Memory).order_by(Memory.created_turn.asc(), Memory.memory_id.asc())
        ).all()
    )
    memory_state = [MemorySchema.model_validate(m) for m in all_memories]
    turn_decisions = active_logger.buffer[start_buffer_idx:]

    # Step 7 (Version Commit)
    hot_ids_now = [m.memory_id for m in all_memories if m.tier == MemoryTier.HOT.value]
    warm_ids_now = [m.memory_id for m in all_memories if m.tier == MemoryTier.WARM.value]
    version_id: Optional[str] = None
    if version_hook is not None and version_manager is None:
        version_id = version_hook(
            {
                "turn": turn,
                "topic_label": topic_label,
                "active_memory_ids": hot_ids_now,
                "warm_memory_ids": warm_ids_now,
                "decision_log": [d.model_dump() for d in turn_decisions],
            }
        )
    else:
        active_vm = version_manager or VersionManager(
            session=session,
            vector_store=vector_store,
            blob_store=blob_store,
            logger=active_logger,
            provider=provider,
        )
        resolved_branch = branch_id or active_vm.active_branch
        parent_version = active_vm.get_head(resolved_branch)
        version_id = active_vm.commit_version(
            active_ids=hot_ids_now,
            warm_ids=warm_ids_now,
            decision_entries=turn_decisions,
            branch_id=resolved_branch,
            parent_version=parent_version,
            topic_label=topic_label,
        )

    # Step 8 (Response Delivery & Token Stats)
    prior_raw_tokens = sum(
        provider.count_tokens(blob_store.load(m.memory_id)["raw_text"] or "")
        for m in all_memories
        if m.memory_id != memory_id and blob_store.exists(m.memory_id)
    )
    full_history_tokens = prior_raw_tokens + provider.count_tokens(
        f"[System Prompt]\n{system_prompt}\n\n[Current User Message]\n{user_message}"
    )
    active_memory_tokens = sum(
        int(m.token_count)
        for m in all_memories
        if m.memory_id != memory_id and m.tier in active_tiers
    )

    stats = TokenStats(
        prompt_tokens=context.token_count,
        response_tokens=response_tokens,
        total_turn_tokens=context.token_count + response_tokens,
        user_message_tokens=user_message_tokens,
        active_memory_tokens=active_memory_tokens,
        hot_count=sum(1 for m in all_memories if m.tier == MemoryTier.HOT.value),
        warm_count=sum(1 for m in all_memories if m.tier == MemoryTier.WARM.value),
        cold_count=sum(1 for m in all_memories if m.tier == MemoryTier.COLD.value),
        archive_count=sum(1 for m in all_memories if m.tier == MemoryTier.ARCHIVE.value),
        token_budget=token_budget,
        budget_utilization=context.token_count / float(token_budget),
        full_history_tokens=full_history_tokens,
        tokens_saved=max(0, full_history_tokens - context.token_count),
    )

    return TurnResult(
        turn=turn,
        response=assistant_response,
        memory_id=memory_id,
        assembled_prompt=context.assembled_prompt,
        token_stats=stats,
        page_faults=page_faults,
        eviction_result=eviction_result,
        decision_log=turn_decisions,
        memory_state=memory_state,
        version_id=version_id,
    )
