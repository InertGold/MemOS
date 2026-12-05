"""Unit tests for Semantic Page Fault Retriever (backend/core/retriever.py)."""

from sqlalchemy.orm import Session

from backend.core.decision_logger import DecisionLogger
from backend.core.retriever import check_page_fault
from backend.models.orm import DecisionLog, Memory
from backend.models.schemas import MemoryTier
from backend.storage.blob_store import BlobStore
from backend.storage.vector_store import VectorStore
from tests.conftest import MockModelProvider


def _insert_memory(
    session: Session,
    blob_store: BlobStore,
    vector_store: VectorStore,
    provider: MockModelProvider,
    memory_id: str,
    text: str,
    tier: MemoryTier,
    created_turn: int,
    last_access_turn: int,
    access_count: int = 1,
) -> Memory:
    emb = provider.get_embedding(text)
    tokens = provider.count_tokens(text)
    blob_store.save(memory_id=memory_id, raw_text=text, embedding_model=provider.embedding_model_name)
    row = Memory(
        memory_id=memory_id,
        created_turn=created_turn,
        last_access_turn=last_access_turn,
        access_count=access_count,
        tier=tier.value,
        pinned=False,
        token_count=tokens,
    )
    session.add(row)
    session.commit()
    vector_store.upsert_memory(
        memory_id=memory_id,
        embedding=emb,
        tier=tier,
        created_turn=created_turn,
        raw_text=text,
    )
    return row


def test_semantic_page_fault_promotes_cold_memory_and_logs(
    db_session: Session,
    blob_store: BlobStore,
    vector_store: VectorStore,
    mock_provider: MockModelProvider,
) -> None:
    logger = DecisionLogger(session=db_session, current_turn=25)

    cold_db = _insert_memory(
        db_session,
        blob_store,
        vector_store,
        mock_provider,
        "m-pg",
        "We chose PostgreSQL 16 because we need JSONB support and strong ACID guarantees.",
        tier=MemoryTier.COLD,
        created_turn=1,
        last_access_turn=1,
        access_count=1,
    )
    hot_active = _insert_memory(
        db_session,
        blob_store,
        vector_store,
        mock_provider,
        "m-active",
        "Our PostgreSQL schema migration uses Alembic.",
        tier=MemoryTier.HOT,
        created_turn=24,
        last_access_turn=24,
        access_count=1,
    )
    archived = _insert_memory(
        db_session,
        blob_store,
        vector_store,
        mock_provider,
        "m-arch",
        "Legacy PostgreSQL 12 deprecation note.",
        tier=MemoryTier.ARCHIVE,
        created_turn=0,
        last_access_turn=0,
        access_count=1,
    )

    query = "What database did we pick and why PostgreSQL?"
    query_emb = mock_provider.get_embedding(query)

    faults = check_page_fault(
        query=query,
        query_embedding=query_emb,
        current_turn=25,
        active_ids=[hot_active.memory_id],
        vector_store=vector_store,
        session=db_session,
        logger=logger,
        blob_store=blob_store,
        provider=mock_provider,
    )

    assert len(faults) == 1
    assert faults[0].memory_id == cold_db.memory_id
    assert faults[0].score > 0.50

    db_session.refresh(cold_db)
    db_session.refresh(archived)
    assert cold_db.tier == MemoryTier.HOT.value
    assert cold_db.access_count == 2
    assert cold_db.last_access_turn == 25
    assert archived.tier == MemoryTier.ARCHIVE.value

    chroma_meta = vector_store.get_memory(cold_db.memory_id)
    assert chroma_meta is not None
    assert chroma_meta["metadata"]["tier"] == MemoryTier.HOT.value

    logs = db_session.query(DecisionLog).filter(DecisionLog.action == "page_in").all()
    assert len(logs) == 1
    assert logs[0].memory_id == cold_db.memory_id


def test_negative_control_drift_query_triggers_no_page_fault(
    db_session: Session,
    blob_store: BlobStore,
    vector_store: VectorStore,
    mock_provider: MockModelProvider,
) -> None:
    logger = DecisionLogger(session=db_session, current_turn=25)
    _insert_memory(
        db_session,
        blob_store,
        vector_store,
        mock_provider,
        "m-pg",
        "We chose PostgreSQL 16 for ACID transactions and JSONB.",
        tier=MemoryTier.COLD,
        created_turn=1,
        last_access_turn=1,
    )

    drift_query = "What pasta recipe and hiking trail should we try on vacation?"
    drift_emb = mock_provider.get_embedding(drift_query)
    faults = check_page_fault(
        query=drift_query,
        query_embedding=drift_emb,
        current_turn=25,
        active_ids=[],
        vector_store=vector_store,
        session=db_session,
        logger=logger,
        blob_store=blob_store,
        provider=mock_provider,
    )
    assert faults == []
    assert db_session.query(DecisionLog).count() == 0


def test_top_k_limit_and_active_warm_exclusion(
    db_session: Session,
    blob_store: BlobStore,
    vector_store: VectorStore,
    mock_provider: MockModelProvider,
) -> None:
    logger = DecisionLogger(session=db_session, current_turn=20)
    warm_active = _insert_memory(
        db_session,
        blob_store,
        vector_store,
        mock_provider,
        "m-warm-active",
        "PostgreSQL 16 warm summary already active.",
        tier=MemoryTier.WARM,
        created_turn=5,
        last_access_turn=5,
    )
    for idx in range(7):
        _insert_memory(
            db_session,
            blob_store,
            vector_store,
            mock_provider,
            f"m-cold-{idx}",
            f"PostgreSQL 16 ACID JSONB shard note {idx}.",
            tier=MemoryTier.COLD,
            created_turn=1,
            last_access_turn=18,
        )

    query = "Tell me about PostgreSQL 16 ACID JSONB shards."
    faults = check_page_fault(
        query=query,
        query_embedding=mock_provider.get_embedding(query),
        current_turn=20,
        active_ids=[warm_active.memory_id],
        vector_store=vector_store,
        session=db_session,
        logger=logger,
        blob_store=blob_store,
        provider=mock_provider,
        top_k=5,
    )
    assert len(faults) == 5
    assert all(f.memory_id != warm_active.memory_id for f in faults)

