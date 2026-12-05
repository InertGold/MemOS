"""Phase 0 verification script for MemOS foundation layer.

Verifies that:
1. SQLite + SQLAlchemy ORM tables (`memories`, `versions`, `decision_log`) initialize and work.
2. ChromaDB initializes locally and manages the `memory_embeddings` collection.
3. BlobStore saves and loads `{memory_id}.json` payloads inside `storage/blobs/`.
4. ModelProvider / OpenAIProvider and `tiktoken` token counting initialize cleanly.
5. FastAPI skeleton imports without errors.
"""

from datetime import datetime, timezone
import json
import tempfile
from pathlib import Path

from sqlalchemy import inspect, text
from sqlalchemy.exc import IntegrityError, StatementError
from sqlalchemy.orm import sessionmaker

from backend.main import app
from backend.models import DecisionAction, MemoryTier
from backend.providers import ModelProvider, OpenAIProvider
from backend.storage import (
    BlobStore,
    DecisionLog,
    Memory,
    VectorStore,
    Version,
    create_db_engine,
    init_db,
)


def verify_sqlite(tmp_root: Path) -> None:
    """Verify SQLite table creation, CRUD, and CHECK constraints."""
    db_file = tmp_root / "test_memos.db"
    test_engine = create_db_engine(f"sqlite:///{db_file.as_posix()}")
    init_db(test_engine)

    inspector = inspect(test_engine)
    tables = set(inspector.get_table_names())
    expected_tables = {"memories", "versions", "decision_log"}
    assert expected_tables.issubset(tables), f"Missing tables: {expected_tables - tables}"

    Session = sessionmaker(bind=test_engine, future=True)
    now_iso = datetime.now(timezone.utc).isoformat()

    with Session() as session:
        mem = Memory(
            memory_id="m-test-001",
            created_turn=1,
            last_access_turn=1,
            access_count=1,
            tier=MemoryTier.HOT.value,
            pinned=False,
            topic_label="architecture",
            token_count=12,
        )
        ver = Version(
            version_id="v-test-001",
            parent_version=None,
            branch_id="main",
            timestamp=now_iso,
            topic_label="architecture",
            active_memories_json=json.dumps(["m-test-001"]),
            warm_memories_json=json.dumps([]),
            decision_log_json=json.dumps([]),
        )
        log = DecisionLog(
            turn=1,
            action=DecisionAction.PIN.value,
            memory_id="m-test-001",
            score=0.95,
            reason="Initial Phase 0 verification record",
            timestamp=now_iso,
        )
        session.add_all([mem, ver, log])
        session.commit()

        loaded_mem = session.get(Memory, "m-test-001")
        assert loaded_mem is not None
        assert loaded_mem.tier == "HOT"

        loaded_ver = session.get(Version, "v-test-001")
        assert loaded_ver is not None
        assert loaded_ver.branch_id == "main"

        logs = session.query(DecisionLog).all()
        assert len(logs) == 1
        assert logs[0].action == "pin"

    # Verify SQLAlchemy enum validation rejects invalid tier values
    with Session() as session:
        try:
            session.execute(
                Memory.__table__.insert().values(
                    memory_id="m-bad-tier",
                    created_turn=1,
                    last_access_turn=1,
                    access_count=0,
                    tier="INVALID_TIER",
                    pinned=False,
                    topic_label="bad",
                    token_count=1,
                )
            )
            session.commit()
            raise AssertionError("Expected enum validation failure for invalid tier")
        except (IntegrityError, StatementError):
            session.rollback()

    # Verify raw SQLite CHECK constraint rejects invalid tier values
    with Session() as session:
        try:
            session.execute(
                text(
                    "INSERT INTO memories "
                    "(memory_id, created_turn, last_access_turn, access_count, tier, pinned, topic_label, token_count) "
                    "VALUES ('m-bad-sql-tier', 1, 1, 0, 'INVALID_TIER', 0, 'bad', 1)"
                )
            )
            session.commit()
            raise AssertionError("Expected SQLite CHECK constraint failure for invalid tier")
        except IntegrityError:
            session.rollback()

    test_engine.dispose()
    print("[PASS] SQLite + SQLAlchemy ORM tables verified.")


def verify_chromadb(tmp_root: Path) -> None:
    """Verify ChromaDB PersistentClient and `memory_embeddings` collection."""
    chroma_dir = tmp_root / "chroma"
    store = VectorStore(persist_directory=chroma_dir)
    assert store.collection_name == "memory_embeddings"

    vec_a = [1.0, 0.0, 0.0, 0.0]
    vec_b = [0.0, 1.0, 0.0, 0.0]

    store.upsert_memory(
        memory_id="m-vec-a",
        embedding=vec_a,
        tier=MemoryTier.HOT,
        created_turn=1,
        raw_text="We use PostgreSQL for relational metadata.",
    )
    store.upsert_memory(
        memory_id="m-vec-b",
        embedding=vec_b,
        tier=MemoryTier.COLD,
        created_turn=2,
        raw_text="Unrelated deployment note.",
    )
    assert store.count() == 2

    results = store.query_similar(query_embedding=[0.99, 0.01, 0.0, 0.0], top_k=2)
    assert len(results) == 2
    assert results[0].memory_id == "m-vec-a"
    assert results[0].similarity > results[1].similarity

    store.update_tier("m-vec-a", MemoryTier.WARM)
    fetched = store.get_memory("m-vec-a")
    assert fetched is not None
    assert fetched["metadata"]["tier"] == "WARM"

    # Release client handles on Windows before temp dir cleanup
    del store
    print("[PASS] ChromaDB `memory_embeddings` collection verified.")


def verify_blob_store(tmp_root: Path) -> None:
    """Verify BlobStore initialization inside `storage/blobs/` and JSON persistence."""
    default_store = BlobStore()
    assert default_store.base_dir.name == "blobs"
    assert default_store.base_dir.parent.name == "storage"
    assert default_store.base_dir.exists()

    raw_text = "We chose PostgreSQL because we need strong ACID guarantees and JSONB."
    memory_id = BlobStore.compute_memory_id(raw_text)

    # Save and load inside default storage/blobs/ then clean up so workspace stays clean
    blob_path = default_store.save(
        memory_id=memory_id,
        raw_text=raw_text,
        embedding_model="text-embedding-3-small",
    )
    try:
        assert blob_path.exists()
        loaded = default_store.load(memory_id)
        assert loaded["raw_text"] == raw_text
        assert loaded["summary"] is None
        assert loaded["embedding_model"] == "text-embedding-3-small"

        updated = default_store.update_summary(memory_id, "PostgreSQL chosen for ACID and JSONB.")
        assert updated["summary"] == "PostgreSQL chosen for ACID and JSONB."
    finally:
        default_store.delete(memory_id)

    # Also test isolated temp directory blob store
    iso_store = BlobStore(base_dir=tmp_root / "blobs")
    iso_store.save(memory_id="m-iso", raw_text="hello", embedding_model="text-embedding-3-small")
    assert iso_store.exists("m-iso")
    print("[PASS] BlobStore JSON persistence in storage/blobs/ verified.")


def verify_provider_and_app() -> None:
    """Verify ModelProvider, OpenAIProvider, tiktoken, and FastAPI skeleton."""
    provider = OpenAIProvider()
    assert isinstance(provider, ModelProvider)
    assert provider.embedding_model_name == "text-embedding-3-small"
    assert provider.summary_model_name == "gpt-4o-mini"
    token_count = provider.count_tokens("MemOS treats LLM context as managed RAM.")
    assert token_count > 0

    route_paths = {route.path for route in app.routes}
    assert "/health" in route_paths
    print(f"[PASS] OpenAIProvider + tiktoken ({token_count} tokens) + FastAPI skeleton verified.")


def main() -> None:
    """Run all Phase 0 foundation checks."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        tmp_root = Path(tmp_dir)
        verify_sqlite(tmp_root)
        verify_chromadb(tmp_root)
        verify_blob_store(tmp_root)
    verify_provider_and_app()
    print("\nAll Phase 0 foundation checks passed.")


if __name__ == "__main__":
    main()
