"""Semantic Page Fault retriever for promoting relevant COLD memories back to active context."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Optional

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.config import RETRIEVAL_THRESHOLD, TOP_K, ScoringWeights
from backend.core.decision_logger import DecisionLogger
from backend.core.memory_scorer import distance_to_similarity, score_memory
from backend.models.orm import Memory
from backend.models.schemas import DecisionAction, MemoryTier
from backend.providers.base import ModelProvider
from backend.storage.blob_store import BlobStore
from backend.storage.vector_store import VectorStore


@dataclass(frozen=True)
class PageFaultResult:
    """Metadata for a memory promoted into active context via Semantic Page Fault."""

    memory_id: str
    score: float
    breakdown: dict[str, float]
    similarity: float
    previous_tier: str
    new_tier: str
    raw_text: Optional[str]
    token_count: int
    reason: str


def check_page_fault(
    query: str,
    query_embedding: Optional[Sequence[float]],
    current_turn: int,
    active_ids: Iterable[str],
    vector_store: VectorStore,
    session: Session,
    logger: DecisionLogger,
    blob_store: Optional[BlobStore] = None,
    provider: Optional[ModelProvider] = None,
    weights: Optional[ScoringWeights | Mapping[str, float]] = None,
    top_k: int = TOP_K,
    retrieval_threshold: float = RETRIEVAL_THRESHOLD,
    include_archived: bool = False,
) -> list[PageFaultResult]:
    """Check non-active memories in VectorStore and page in candidates scoring > threshold."""
    if query_embedding is None:
        if provider is None:
            raise ValueError("Either query_embedding or provider must be supplied to check_page_fault.")
        resolved_embedding: list[float] = list(provider.get_embedding(query))
    else:
        resolved_embedding = [float(x) for x in query_embedding]

    exclude_set = set(active_ids)
    if not include_archived:
        archived_ids = session.scalars(
            select(Memory.memory_id).where(Memory.tier == MemoryTier.ARCHIVE.value)
        ).all()
        exclude_set.update(archived_ids)

    candidates = vector_store.query_similar(
        query_embedding=resolved_embedding,
        top_k=top_k,
        exclude_ids=list(exclude_set),
    )

    faults: list[PageFaultResult] = []
    for candidate in candidates:
        memory = session.get(Memory, candidate.memory_id)
        if memory is None:
            continue
        if not include_archived and memory.tier == MemoryTier.ARCHIVE.value:
            continue

        relevance = distance_to_similarity(candidate.distance)
        score, breakdown = score_memory(
            memory=memory,
            query_embedding=resolved_embedding,
            current_turn=current_turn,
            weights=weights,
            precomputed_relevance=relevance,
        )

        if score > retrieval_threshold:
            previous_tier = (
                memory.tier.value if isinstance(memory.tier, MemoryTier) else str(memory.tier)
            )
            raw_text: Optional[str] = None
            if blob_store is not None and blob_store.exists(memory.memory_id):
                raw_text = blob_store.load(memory.memory_id)["raw_text"]
                if provider is not None and raw_text is not None:
                    memory.token_count = provider.count_tokens(raw_text)

            memory.access_count = int(memory.access_count) + 1
            memory.last_access_turn = int(current_turn)
            memory.tier = MemoryTier.HOT.value

            vector_store.update_tier(memory.memory_id, MemoryTier.HOT)

            reason = (
                f"Semantic Page Fault: promoted from {previous_tier} to HOT "
                f"(score={score:.3f} > threshold {retrieval_threshold:.2f}, "
                f"relevance={breakdown['relevance']:.2f})"
            )
            logger.log(
                action=DecisionAction.PAGE_IN,
                memory_id=memory.memory_id,
                score=score,
                reason=reason,
                turn=current_turn,
            )

            faults.append(
                PageFaultResult(
                    memory_id=memory.memory_id,
                    score=score,
                    breakdown=breakdown,
                    similarity=relevance,
                    previous_tier=previous_tier,
                    new_tier=MemoryTier.HOT.value,
                    raw_text=raw_text,
                    token_count=int(memory.token_count),
                    reason=reason,
                )
            )

    if faults:
        session.flush()
        if logger.auto_commit:
            session.commit()

    faults.sort(key=lambda item: (item.score, item.similarity), reverse=True)
    return faults


class Retriever:
    """Object-oriented wrapper around Semantic Page Fault retrieval."""

    def __init__(
        self,
        vector_store: VectorStore,
        session: Session,
        logger: DecisionLogger,
        blob_store: Optional[BlobStore] = None,
        provider: Optional[ModelProvider] = None,
        weights: Optional[ScoringWeights | Mapping[str, float]] = None,
        top_k: int = TOP_K,
        retrieval_threshold: float = RETRIEVAL_THRESHOLD,
    ) -> None:
        self.vector_store = vector_store
        self.session = session
        self.logger = logger
        self.blob_store = blob_store
        self.provider = provider
        self.weights = weights
        self.top_k = top_k
        self.retrieval_threshold = retrieval_threshold

    def check_page_fault(
        self,
        query: str,
        query_embedding: Optional[Sequence[float]],
        current_turn: int,
        active_ids: Iterable[str],
        include_archived: bool = False,
    ) -> list[PageFaultResult]:
        """Delegate to :func:`check_page_fault` with configured dependencies."""
        return check_page_fault(
            query=query,
            query_embedding=query_embedding,
            current_turn=current_turn,
            active_ids=active_ids,
            vector_store=self.vector_store,
            session=self.session,
            logger=self.logger,
            blob_store=self.blob_store,
            provider=self.provider,
            weights=self.weights,
            top_k=self.top_k,
            retrieval_threshold=self.retrieval_threshold,
            include_archived=include_archived,
        )
