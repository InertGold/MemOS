"""Memory inspection and lifecycle control API router."""

from typing import Optional

from fastapi import APIRouter, Body, Depends, HTTPException, Request, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.api.deps import (
    count_memories_by_tier,
    get_blob_store,
    get_db,
    get_model_provider,
    get_vector_store,
    resolve_current_turn,
)
from backend.core.decision_logger import DecisionLogger
from backend.core.eviction_engine import (
    expand_memory,
    force_evict_memory,
    pin_memory,
    restore_memory,
    unpin_memory,
)
from backend.core.memory_scorer import score_memory
from backend.core.version_manager import VersionManager
from backend.models.orm import Memory
from backend.models.schemas import (
    MemoryActionRequest,
    MemoryActionResponse,
    MemoryExpandResponse,
    MemorySchema,
    MemoryStateItem,
    MemoryStateResponse,
    MemoryTier,
)
from backend.providers.base import ModelProvider
from backend.storage.blob_store import BlobStore
from backend.storage.vector_store import VectorStore

router = APIRouter(prefix="/memory", tags=["memory"])


def _resolve_reference_embedding(
    request: Request,
    memories: list[Memory],
    vector_store: VectorStore,
) -> Optional[list[float]]:
    """Find the most recent reference embedding for live memory scoring."""
    ref_id = getattr(request.app.state, "last_reference_memory_id", None)
    if ref_id:
        record = vector_store.get_memory(ref_id)
        if record is not None and record.get("embedding") is not None:
            return list(record["embedding"])

    if not memories:
        return None

    latest = max(memories, key=lambda m: (int(m.last_access_turn), int(m.created_turn), m.memory_id))
    record = vector_store.get_memory(latest.memory_id)
    if record is not None and record.get("embedding") is not None:
        return list(record["embedding"])
    return None


@router.get("/state", response_model=MemoryStateResponse)
def get_memory_state(
    request: Request,
    db: Session = Depends(get_db),
    vector_store: VectorStore = Depends(get_vector_store),
) -> MemoryStateResponse:
    """Return the current tier, score, and topic listing for all memories."""
    current_turn = resolve_current_turn(db)
    memories = list(
        db.scalars(
            select(Memory).order_by(Memory.created_turn.asc(), Memory.memory_id.asc())
        ).all()
    )
    ref_embedding = _resolve_reference_embedding(request, memories, vector_store)

    items: list[MemoryStateItem] = []
    for mem in memories:
        vec_record = vector_store.get_memory(mem.memory_id)
        mem_embedding = vec_record.get("embedding") if vec_record else None
        if (
            ref_embedding is not None
            and mem_embedding is not None
            and len(ref_embedding) == len(mem_embedding)
        ):
            score, breakdown = score_memory(
                memory=mem,
                query_embedding=ref_embedding,
                current_turn=current_turn,
                memory_embedding=mem_embedding,
            )
        else:
            score, breakdown = score_memory(
                memory=mem,
                query_embedding=[],
                current_turn=current_turn,
                precomputed_relevance=0.0,
            )

        tier_enum = mem.tier if isinstance(mem.tier, MemoryTier) else MemoryTier(str(mem.tier))
        items.append(
            MemoryStateItem(
                memory_id=mem.memory_id,
                tier=tier_enum,
                score=round(score, 6),
                topic=mem.topic_label,
                pinned=bool(mem.pinned),
                created_turn=int(mem.created_turn),
                last_access_turn=int(mem.last_access_turn),
                access_count=int(mem.access_count),
                token_count=int(mem.token_count),
                score_breakdown={k: round(v, 6) for k, v in breakdown.items()},
            )
        )

    vm = VersionManager(session=db)
    return MemoryStateResponse(
        memories=items,
        total_count=len(items),
        active_branch=vm.active_branch,
        current_turn=current_turn,
        counts_by_tier=count_memories_by_tier(memories),
    )


@router.post("/{memory_id}/pin", response_model=MemoryActionResponse)
def pin_memory_endpoint(
    memory_id: str,
    payload: Optional[MemoryActionRequest] = Body(default=None),
    db: Session = Depends(get_db),
) -> MemoryActionResponse:
    """Pin a memory to protect it from eviction and compression."""
    turn = resolve_current_turn(db)
    logger = DecisionLogger(session=db, current_turn=turn)
    try:
        mem = pin_memory(
            session=db,
            memory_id=memory_id,
            turn=turn,
            logger=logger,
            reason=payload.reason if payload else None,
        )
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Memory '{memory_id}' not found.",
        ) from exc

    return MemoryActionResponse(
        memory=MemorySchema.model_validate(mem),
        decision=logger.buffer[-1] if logger.buffer else None,
    )


@router.post("/{memory_id}/unpin", response_model=MemoryActionResponse)
def unpin_memory_endpoint(
    memory_id: str,
    payload: Optional[MemoryActionRequest] = Body(default=None),
    db: Session = Depends(get_db),
) -> MemoryActionResponse:
    """Unpin a memory so it participates normally in eviction and compression."""
    turn = resolve_current_turn(db)
    logger = DecisionLogger(session=db, current_turn=turn)
    try:
        mem = unpin_memory(
            session=db,
            memory_id=memory_id,
            turn=turn,
            logger=logger,
            reason=payload.reason if payload else None,
        )
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Memory '{memory_id}' not found.",
        ) from exc

    return MemoryActionResponse(
        memory=MemorySchema.model_validate(mem),
        decision=logger.buffer[-1] if logger.buffer else None,
    )


@router.post("/{memory_id}/evict", response_model=MemoryActionResponse)
def force_evict_memory_endpoint(
    memory_id: str,
    payload: Optional[MemoryActionRequest] = Body(default=None),
    db: Session = Depends(get_db),
    vector_store: VectorStore = Depends(get_vector_store),
) -> MemoryActionResponse:
    """Force-evict a memory directly to ARCHIVE."""
    turn = resolve_current_turn(db)
    logger = DecisionLogger(session=db, current_turn=turn)
    try:
        mem = force_evict_memory(
            session=db,
            memory_id=memory_id,
            turn=turn,
            logger=logger,
            vector_store=vector_store,
            target_tier=MemoryTier.ARCHIVE,
            reason=payload.reason if payload else None,
        )
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Memory '{memory_id}' not found.",
        ) from exc

    return MemoryActionResponse(
        memory=MemorySchema.model_validate(mem),
        decision=logger.buffer[-1] if logger.buffer else None,
    )


@router.post("/{memory_id}/restore", response_model=MemoryActionResponse)
def restore_memory_endpoint(
    memory_id: str,
    payload: Optional[MemoryActionRequest] = Body(default=None),
    db: Session = Depends(get_db),
    blob_store: BlobStore = Depends(get_blob_store),
    vector_store: VectorStore = Depends(get_vector_store),
    provider: ModelProvider = Depends(get_model_provider),
) -> MemoryActionResponse:
    """Force-restore an ARCHIVE or COLD memory back into HOT active context."""
    turn = resolve_current_turn(db)
    logger = DecisionLogger(session=db, current_turn=turn)
    try:
        mem = restore_memory(
            session=db,
            memory_id=memory_id,
            turn=turn,
            logger=logger,
            blob_store=blob_store,
            provider=provider,
            vector_store=vector_store,
            reason=payload.reason if payload else None,
        )
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Memory '{memory_id}' not found.",
        ) from exc

    return MemoryActionResponse(
        memory=MemorySchema.model_validate(mem),
        decision=logger.buffer[-1] if logger.buffer else None,
    )


@router.get("/{memory_id}/expand", response_model=MemoryExpandResponse)
def expand_memory_endpoint(
    memory_id: str,
    db: Session = Depends(get_db),
    blob_store: BlobStore = Depends(get_blob_store),
) -> MemoryExpandResponse:
    """Retrieve the original verbatim text of a WARM/compressed memory from BlobStore."""
    turn = resolve_current_turn(db)
    logger = DecisionLogger(session=db, current_turn=turn)
    try:
        raw_text = expand_memory(
            session=db,
            memory_id=memory_id,
            turn=turn,
            logger=logger,
            blob_store=blob_store,
        )
    except (KeyError, FileNotFoundError) as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Memory '{memory_id}' not found.",
        ) from exc

    mem = db.get(Memory, memory_id)
    if mem is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Memory '{memory_id}' not found.",
        )
    blob = blob_store.load(memory_id)
    tier_enum = mem.tier if isinstance(mem.tier, MemoryTier) else MemoryTier(str(mem.tier))
    return MemoryExpandResponse(
        memory_id=memory_id,
        tier=tier_enum,
        raw_text=raw_text,
        summary=blob.get("summary"),
        token_count=int(mem.token_count),
    )
