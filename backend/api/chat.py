"""Chat API router wrapping the MemOS Step 1-8 turn pipeline."""

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.api.deps import (
    get_blob_store,
    get_db,
    get_model_provider,
    get_token_budget,
    get_vector_store,
    resolve_next_turn,
)
from backend.core.decision_logger import DecisionLogger
from backend.core.eviction_engine import PinnedBudgetExceededError
from backend.core.pipeline import process_turn
from backend.core.version_manager import VersionManager
from backend.models.orm import Version
from backend.models.schemas import (
    ChatRequest,
    ChatResponse,
    PageFaultSchema,
    TokenStatsSchema,
)
from backend.providers.base import ModelProvider
from backend.storage.blob_store import BlobStore
from backend.storage.vector_store import VectorStore

router = APIRouter(prefix="/chat", tags=["chat"])


@router.post("/message", response_model=ChatResponse)
def send_chat_message(
    payload: ChatRequest,
    request: Request,
    db: Session = Depends(get_db),
    blob_store: BlobStore = Depends(get_blob_store),
    vector_store: VectorStore = Depends(get_vector_store),
    provider: ModelProvider = Depends(get_model_provider),
    token_budget: int = Depends(get_token_budget),
) -> ChatResponse:
    """Execute the full Step 1-8 MemOS pipeline for a user message."""
    turn = resolve_next_turn(db)
    logger = DecisionLogger(session=db, current_turn=turn)
    vm = VersionManager(
        session=db,
        vector_store=vector_store,
        blob_store=blob_store,
        logger=logger,
        provider=provider,
    )

    target_branch = payload.branch_id
    if target_branch is not None and target_branch != vm.active_branch:
        known_branches = {branch.branch_id for branch in vm.list_branches()}
        has_any_commit = db.scalar(select(Version.version_id).limit(1)) is not None
        if target_branch in known_branches or target_branch == "main":
            try:
                vm.switch_branch(target_branch, vector_store=vector_store)
            except KeyError as exc:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=str(exc),
                ) from exc
        elif has_any_commit:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Branch '{target_branch}' not found.",
            )

    try:
        result = process_turn(
            user_message=payload.message,
            turn=turn,
            provider=provider,
            session=db,
            vector_store=vector_store,
            blob_store=blob_store,
            logger=logger,
            token_budget=token_budget,
            topic_label=payload.topic_label,
            version_manager=vm,
            branch_id=target_branch,
        )
    except PinnedBudgetExceededError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    request.app.state.last_reference_memory_id = result.memory_id

    resolved_branch = vm.active_branch
    if result.version_id is not None:
        committed = vm.get_version(result.version_id)
        if committed is not None:
            resolved_branch = committed.branch_id

    return ChatResponse(
        turn=result.turn,
        reply=result.response,
        memory_id=result.memory_id,
        version_id=result.version_id,
        branch_id=resolved_branch,
        token_stats=TokenStatsSchema.model_validate(result.token_stats),
        page_faults=[PageFaultSchema.model_validate(pf) for pf in result.page_faults],
        decision_log=result.decision_log,
    )
