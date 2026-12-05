"""Git-style version history, inspection, rollback, and branching API router."""

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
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
from backend.core.version_manager import VersionManager
from backend.models.orm import Memory
from backend.models.schemas import (
    VersionBranchRequest,
    VersionBranchResponse,
    VersionManifestResponse,
    VersionRollbackResponse,
    VersionTimelineResponse,
)
from backend.providers.base import ModelProvider
from backend.storage.blob_store import BlobStore
from backend.storage.vector_store import VectorStore

router = APIRouter(prefix="/versions", tags=["versions"])


@router.get("", response_model=VersionTimelineResponse)
def list_versions(
    branch_id: Optional[str] = Query(default=None, description="Optional branch ID; defaults to active branch."),
    include_ancestors: bool = Query(default=False, description="Include parent branch commits in the timeline."),
    db: Session = Depends(get_db),
    blob_store: BlobStore = Depends(get_blob_store),
    vector_store: VectorStore = Depends(get_vector_store),
    provider: ModelProvider = Depends(get_model_provider),
) -> VersionTimelineResponse:
    """List the commit timeline for the current (or requested) branch."""
    vm = VersionManager(
        session=db,
        vector_store=vector_store,
        blob_store=blob_store,
        provider=provider,
    )
    target_branch = branch_id.strip() if branch_id and branch_id.strip() else vm.active_branch
    history = vm.get_branch_history(target_branch, include_ancestors=include_ancestors)
    return VersionTimelineResponse(
        branch_id=target_branch,
        head_version_id=vm.get_head(target_branch),
        versions=[VersionManifestResponse.from_version_schema(v) for v in history],
        branches=vm.list_branches(),
    )


@router.get("/{version_id}", response_model=VersionManifestResponse)
def inspect_version(
    version_id: str,
    db: Session = Depends(get_db),
    blob_store: BlobStore = Depends(get_blob_store),
    vector_store: VectorStore = Depends(get_vector_store),
    provider: ModelProvider = Depends(get_model_provider),
) -> VersionManifestResponse:
    """Inspect a specific version commit's manifest."""
    vm = VersionManager(
        session=db,
        vector_store=vector_store,
        blob_store=blob_store,
        provider=provider,
    )
    version = vm.get_version(version_id)
    if version is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Version '{version_id}' not found.",
        )
    return VersionManifestResponse.from_version_schema(version)


@router.post("/{version_id}/rollback", response_model=VersionRollbackResponse)
def rollback_version(
    version_id: str,
    db: Session = Depends(get_db),
    blob_store: BlobStore = Depends(get_blob_store),
    vector_store: VectorStore = Depends(get_vector_store),
    provider: ModelProvider = Depends(get_model_provider),
) -> VersionRollbackResponse:
    """Roll back SQLite and ChromaDB memory state to ``version_id``."""
    turn = resolve_current_turn(db)
    logger = DecisionLogger(session=db, current_turn=turn)
    vm = VersionManager(
        session=db,
        vector_store=vector_store,
        blob_store=blob_store,
        logger=logger,
        provider=provider,
    )
    try:
        restored = vm.rollback_to_version(version_id, vector_store=vector_store, turn=turn)
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Version '{version_id}' not found.",
        ) from exc

    memories = list(db.scalars(select(Memory)).all())
    return VersionRollbackResponse(
        rolled_back_to=VersionManifestResponse.from_version_schema(restored),
        active_branch=vm.active_branch,
        memory_counts=count_memories_by_tier(memories),
    )


@router.post("/{version_id}/branch", response_model=VersionBranchResponse, status_code=status.HTTP_201_CREATED)
def branch_version(
    version_id: str,
    payload: VersionBranchRequest,
    db: Session = Depends(get_db),
    blob_store: BlobStore = Depends(get_blob_store),
    vector_store: VectorStore = Depends(get_vector_store),
    provider: ModelProvider = Depends(get_model_provider),
) -> VersionBranchResponse:
    """Fork a new independent branch from ``version_id`` and switch to it."""
    turn = resolve_current_turn(db)
    logger = DecisionLogger(session=db, current_turn=turn)
    vm = VersionManager(
        session=db,
        vector_store=vector_store,
        blob_store=blob_store,
        logger=logger,
        provider=provider,
    )
    try:
        branch_info = vm.branch_from_version(
            version_id=version_id,
            new_branch_id=payload.new_branch_id,
            vector_store=vector_store,
            turn=turn,
        )
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Version '{version_id}' not found.",
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(exc),
        ) from exc

    return VersionBranchResponse(
        branch=branch_info,
        forked_from_version=version_id,
    )
