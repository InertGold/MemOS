"""Unit tests for Two-Stage Eviction & Compression Engine and DecisionLogger."""

from sqlalchemy.orm import Session

from backend.core.compressor import Compressor
from backend.core.decision_logger import DecisionLogger
from backend.core.eviction_engine import (
    PinnedBudgetExceededError,
    expand_memory,
    force_evict_memory,
    pin_memory,
    restore_memory,
    run_eviction_pass,
    unpin_memory,
)
from backend.models.orm import DecisionLog, Memory
from backend.models.schemas import DecisionAction, MemoryTier
from backend.storage.blob_store import BlobStore
from backend.storage.vector_store import VectorStore
from tests.conftest import MockModelProvider


def _seed_memory(
    session: Session,
    blob_store: BlobStore,
    vector_store: VectorStore,
    provider: MockModelProvider,
    memory_id: str,
    raw_text: str,
    embedding: list[float],
    created_turn: int,
    last_access_turn: int,
    access_count: int = 1,
    tier: MemoryTier = MemoryTier.HOT,
    pinned: bool = False,
    token_count: int | None = None,
) -> Memory:
    tokens = token_count if token_count is not None else provider.count_tokens(raw_text)
    blob_store.save(
        memory_id=memory_id,
        raw_text=raw_text,
        embedding_model=provider.embedding_model_name,
    )
    mem = Memory(
        memory_id=memory_id,
        created_turn=created_turn,
        last_access_turn=last_access_turn,
        access_count=access_count,
        tier=tier.value,
        pinned=pinned,
        topic_label=None,
        token_count=tokens,
    )
    session.add(mem)
    session.commit()
    vector_store.upsert_memory(
        memory_id=memory_id,
        embedding=embedding,
        tier=tier,
        created_turn=created_turn,
        raw_text=raw_text,
    )
    return mem


def test_eviction_skipped_when_within_budget(
    db_session: Session,
    blob_store: BlobStore,
    vector_store: VectorStore,
    mock_provider: MockModelProvider,
) -> None:
    logger = DecisionLogger(session=db_session, current_turn=5)
    compressor = Compressor(provider=mock_provider, blob_store=blob_store)

    m1 = _seed_memory(
        db_session,
        blob_store,
        vector_store,
        mock_provider,
        "m-1",
        "Short PostgreSQL note.",
        [1.0, 0.0],
        created_turn=1,
        last_access_turn=1,
        token_count=50,
    )
    res = run_eviction_pass(
        active_memories=[m1],
        new_memory_tokens=100,
        budget=500,
        logger=logger,
        query_embedding=[1.0, 0.0],
        current_turn=5,
        compressor=compressor,
        session=db_session,
        vector_store=vector_store,
    )
    assert res.compressed_ids == []
    assert res.evicted_ids == []
    assert m1.tier == MemoryTier.HOT.value
    assert db_session.query(DecisionLog).count() == 0


def test_pinned_hard_skip_and_budget_exceeded_error(
    db_session: Session,
    blob_store: BlobStore,
    vector_store: VectorStore,
    mock_provider: MockModelProvider,
) -> None:
    logger = DecisionLogger(session=db_session, current_turn=20)
    compressor = Compressor(provider=mock_provider, blob_store=blob_store)

    # Pinned memory has ZERO relevance and old access turn (would otherwise score lowest),
    # yet must be skipped while higher-scoring unpinned memory is evicted.
    m_pinned = _seed_memory(
        db_session,
        blob_store,
        vector_store,
        mock_provider,
        "m-pinned",
        "HIPAA requires AES-256 encryption at rest for all patient tables.",
        [0.0, 1.0],
        created_turn=1,
        last_access_turn=1,
        access_count=1,
        tier=MemoryTier.HOT,
        pinned=True,
        token_count=120,
    )
    m_unpinned = _seed_memory(
        db_session,
        blob_store,
        vector_store,
        mock_provider,
        "m-unpinned",
        "Temporary Docker build debugging notes from yesterday.",
        [0.1, 0.9],
        created_turn=2,
        last_access_turn=2,
        access_count=1,
        tier=MemoryTier.HOT,
        pinned=False,
        token_count=120,
    )

    res = run_eviction_pass(
        active_memories=[m_pinned, m_unpinned],
        new_memory_tokens=40,
        budget=200,
        logger=logger,
        query_embedding=[1.0, 0.0],
        current_turn=20,
        compressor=compressor,
        session=db_session,
        vector_store=vector_store,
    )
    assert m_pinned.tier == MemoryTier.HOT.value
    assert "m-pinned" in res.skipped_pinned_ids
    assert m_unpinned.tier == MemoryTier.COLD.value
    assert "m-unpinned" in res.evicted_ids

    # Pinned memories alone > budget must raise PinnedBudgetExceededError
    m_pinned_2 = _seed_memory(
        db_session,
        blob_store,
        vector_store,
        mock_provider,
        "m-pinned-2",
        "Second pinned constraint requiring strict SOC2 logging.",
        [1.0, 0.0],
        created_turn=3,
        last_access_turn=3,
        pinned=True,
        token_count=120,
    )
    try:
        run_eviction_pass(
            active_memories=[m_pinned, m_pinned_2],
            new_memory_tokens=0,
            budget=200,
            logger=logger,
            query_embedding=[1.0, 0.0],
            current_turn=20,
            compressor=compressor,
            session=db_session,
            vector_store=vector_store,
        )
        raise AssertionError("Expected PinnedBudgetExceededError")
    except PinnedBudgetExceededError:
        pass


def test_hysteresis_and_ascending_compression_eviction(
    db_session: Session,
    blob_store: BlobStore,
    vector_store: VectorStore,
    mock_provider: MockModelProvider,
) -> None:
    logger = DecisionLogger(session=db_session, current_turn=10)
    compressor = Compressor(provider=mock_provider, blob_store=blob_store)

    # Weights chosen so score == relevance cleanly for controlled boundary testing
    weights = {"w1": 0.0, "w2": 0.0, "w3": 1.0, "w4": 0.0}

    # m_warm_near: WARM with score=0.33 (within HYSTERESIS_BAND=0.03 of WARM_THRESHOLD=0.35)
    m_warm_near = _seed_memory(
        db_session,
        blob_store,
        vector_store,
        mock_provider,
        "m-warm-near",
        "Summary of caching TTL configuration.",
        [0.33, (1.0 - 0.33**2) ** 0.5],
        created_turn=1,
        last_access_turn=1,
        tier=MemoryTier.WARM,
        token_count=60,
    )
    # m_hot_mid: HOT with score=0.45 (clearly in WARM band [0.35, 0.57)) -> compresses HOT -> WARM
    m_hot_mid = _seed_memory(
        db_session,
        blob_store,
        vector_store,
        mock_provider,
        "m-hot-mid",
        (
            "PostgreSQL 16 connection pool uses PgBouncer with max 100 client connections, "
            "transaction pooling mode, statement timeout 5000ms, and idle timeout 60s."
        ),
        [0.45, (1.0 - 0.45**2) ** 0.5],
        created_turn=2,
        last_access_turn=2,
        tier=MemoryTier.HOT,
        token_count=100,
    )
    # m_hot_low: HOT with score=0.20 (below 0.32) -> evicts directly to COLD
    m_hot_low = _seed_memory(
        db_session,
        blob_store,
        vector_store,
        mock_provider,
        "m-hot-low",
        "Old irrelevant typo discussion about README formatting.",
        [0.20, (1.0 - 0.20**2) ** 0.5],
        created_turn=3,
        last_access_turn=3,
        tier=MemoryTier.HOT,
        token_count=80,
    )

    res = run_eviction_pass(
        active_memories=[m_warm_near, m_hot_mid, m_hot_low],
        new_memory_tokens=20,
        budget=130,
        logger=logger,
        query_embedding=[1.0, 0.0],
        current_turn=10,
        compressor=compressor,
        session=db_session,
        vector_store=vector_store,
        weights=weights,
    )

    assert m_hot_low.tier == MemoryTier.COLD.value
    assert "m-warm-near" in res.skipped_hysteresis_ids
    assert m_warm_near.tier == MemoryTier.WARM.value
    assert m_hot_mid.tier == MemoryTier.WARM.value
    assert res.final_tokens <= 130


def test_all_eight_decision_logger_actions_persist_to_sqlite(
    db_session: Session,
    blob_store: BlobStore,
    vector_store: VectorStore,
    mock_provider: MockModelProvider,
) -> None:
    logger = DecisionLogger(session=db_session, current_turn=1)
    compressor = Compressor(provider=mock_provider, blob_store=blob_store)

    raw_text = (
        "Backend stack uses FastAPI 0.115 with SQLAlchemy 2.0 and PostgreSQL 16 running "
        "on port 5432 with automated Alembic schema migrations."
    )
    mem = _seed_memory(
        db_session,
        blob_store,
        vector_store,
        mock_provider,
        "m-ops",
        raw_text,
        [1.0, 0.0],
        created_turn=1,
        last_access_turn=1,
        tier=MemoryTier.HOT,
    )

    # pin, unpin, compress (via eviction), expand, force_evict, restore, page_in, evict
    pin_memory(db_session, mem.memory_id, turn=2, logger=logger)
    assert mem.pinned is True

    unpin_memory(db_session, mem.memory_id, turn=3, logger=logger)
    assert mem.pinned is False

    # Force a compression via eviction score in [0.35, 0.57)
    run_eviction_pass(
        active_memories=[mem],
        new_memory_tokens=500,
        budget=515,
        logger=logger,
        query_embedding=[0.45, (1.0 - 0.45**2) ** 0.5],
        current_turn=4,
        compressor=compressor,
        session=db_session,
        vector_store=vector_store,
        weights={"w1": 0.0, "w2": 0.0, "w3": 1.0, "w4": 0.0},
    )
    assert mem.tier == MemoryTier.WARM.value

    expanded = expand_memory(db_session, mem.memory_id, turn=5, logger=logger, blob_store=blob_store)
    assert expanded == raw_text

    force_evict_memory(
        db_session,
        mem.memory_id,
        turn=6,
        logger=logger,
        vector_store=vector_store,
        target_tier=MemoryTier.ARCHIVE,
    )
    assert mem.tier == MemoryTier.ARCHIVE.value

    restore_memory(
        db_session,
        mem.memory_id,
        turn=7,
        logger=logger,
        blob_store=blob_store,
        provider=mock_provider,
        vector_store=vector_store,
    )
    assert mem.tier == MemoryTier.HOT.value

    # Direct evict & page_in entries
    logger.log(DecisionAction.EVICT, mem.memory_id, 0.18, reason="Test eviction entry", turn=8)
    logger.log(DecisionAction.PAGE_IN, mem.memory_id, 0.88, reason="Test page_in entry", turn=9)

    persisted_actions = {row.action for row in logger.get_logs(memory_id=mem.memory_id)}
    expected_actions = {
        "evict",
        "compress",
        "page_in",
        "pin",
        "unpin",
        "force_evict",
        "restore",
        "expand",
    }
    assert expected_actions.issubset(persisted_actions)


def test_stage2_strict_budget_fallback_even_with_high_scores(
    db_session: Session,
    blob_store: BlobStore,
    vector_store: VectorStore,
    mock_provider: MockModelProvider,
) -> None:
    logger = DecisionLogger(session=db_session, current_turn=10)
    compressor = Compressor(provider=mock_provider, blob_store=blob_store)
    weights = {"w1": 0.0, "w2": 0.0, "w3": 1.0, "w4": 0.0}

    # Both memories have high scores (>= 0.60 and inside HOT hysteresis 0.58),
    # yet budget=100 forces Stage 2 compression / eviction in ascending score order.
    m_lower = _seed_memory(
        db_session,
        blob_store,
        vector_store,
        mock_provider,
        "m-lower",
        (
            "PostgreSQL 16 indexing configuration uses GIN indexes for JSONB payload columns "
            "and B-tree indexes for foreign keys and timestamps."
        ),
        [0.58, (1.0 - 0.58**2) ** 0.5],
        created_turn=1,
        last_access_turn=1,
        tier=MemoryTier.HOT,
        token_count=80,
    )
    m_higher = _seed_memory(
        db_session,
        blob_store,
        vector_store,
        mock_provider,
        "m-higher",
        "PostgreSQL primary server handles 5000 queries per second.",
        [0.90, (1.0 - 0.90**2) ** 0.5],
        created_turn=2,
        last_access_turn=2,
        tier=MemoryTier.HOT,
        token_count=80,
    )

    res = run_eviction_pass(
        active_memories=[m_lower, m_higher],
        new_memory_tokens=10,
        budget=100,
        logger=logger,
        query_embedding=[1.0, 0.0],
        current_turn=10,
        compressor=compressor,
        session=db_session,
        vector_store=vector_store,
        weights=weights,
    )
    assert res.final_tokens <= 100
    # Lower scoring memory should have been acted on before m_higher
    assert m_lower.tier in (MemoryTier.WARM.value, MemoryTier.COLD.value)
    assert m_higher.tier == MemoryTier.HOT.value

