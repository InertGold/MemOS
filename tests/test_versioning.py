"""Unit tests for Git-style VersionManager, Losslessness, and Branch Independence."""

from pathlib import Path

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from backend.core.compressor import Compressor
from backend.core.decision_logger import DecisionLogger
from backend.core.pipeline import process_turn
from backend.core.version_manager import VersionManager
from backend.models.orm import DecisionLog, Memory
from backend.models.schemas import DecisionAction, MemoryTier
from backend.storage.blob_store import BlobStore
from backend.storage.db import create_db_engine, init_db
from backend.storage.vector_store import VectorStore
from tests.conftest import MockModelProvider


def _seed_memory(
    session: Session,
    blob_store: BlobStore,
    vector_store: VectorStore,
    provider: MockModelProvider,
    memory_id: str,
    raw_text: str,
    created_turn: int,
    tier: MemoryTier = MemoryTier.HOT,
    topic_label: str | None = None,
) -> Memory:
    emb = provider.get_embedding(raw_text)
    tokens = provider.count_tokens(raw_text)
    blob_store.save(
        memory_id=memory_id,
        raw_text=raw_text,
        embedding_model=provider.embedding_model_name,
    )
    row = Memory(
        memory_id=memory_id,
        created_turn=created_turn,
        last_access_turn=created_turn,
        access_count=1,
        tier=tier.value,
        pinned=False,
        topic_label=topic_label,
        token_count=tokens,
    )
    session.add(row)
    session.commit()
    vector_store.upsert_memory(
        memory_id=memory_id,
        embedding=emb,
        tier=tier,
        created_turn=created_turn,
        raw_text=raw_text,
    )
    return row


def test_commit_version_get_version_and_branch_history(
    db_session: Session,
    blob_store: BlobStore,
    vector_store: VectorStore,
    mock_provider: MockModelProvider,
) -> None:
    _seed_memory(
        db_session,
        blob_store,
        vector_store,
        mock_provider,
        "m-1",
        "We chose PostgreSQL 16 for JSONB indexing and ACID transactions.",
        created_turn=1,
        topic_label="database",
    )
    _seed_memory(
        db_session,
        blob_store,
        vector_store,
        mock_provider,
        "m-2",
        "All REST endpoints validate JWT bearer tokens with RS256.",
        created_turn=2,
        topic_label="auth",
    )

    vm = VersionManager(session=db_session, vector_store=vector_store, blob_store=blob_store)

    v1 = vm.commit_version(
        active_ids=["m-1"],
        warm_ids=[],
        decision_entries=[],
        branch_id="main",
        parent_version=None,
        timestamp="2026-01-01T00:00:00+00:00",
    )
    # Identical active/warm/decisions and identical timestamp must still yield unique IDs.
    v1_dup = vm.commit_version(
        active_ids=["m-1"],
        warm_ids=[],
        decision_entries=[],
        branch_id="main",
        parent_version=v1,
        timestamp="2026-01-01T00:00:00+00:00",
    )
    v2 = vm.commit_version(
        active_ids=["m-2"],
        warm_ids=["m-1"],
        decision_entries=[
            {
                "action": "compress",
                "memory": "m-1",
                "reason": "Score below HOT threshold",
                "score": 0.42,
            }
        ],
        branch_id="main",
        parent_version=v1_dup,
        topic_label="auth-transition",
    )

    assert v1.startswith("v-")
    assert len({v1, v1_dup, v2}) == 3

    manifest_v1 = vm.get_version(v1)
    assert manifest_v1 is not None
    assert manifest_v1.parent_version is None
    assert manifest_v1.branch_id == "main"
    assert manifest_v1.topic_label == "database"
    assert manifest_v1.active_memories == ["m-1"]
    assert manifest_v1.warm_memories == []

    manifest_v2 = vm.get_version(v2)
    assert manifest_v2 is not None
    assert manifest_v2.parent_version == v1_dup
    assert manifest_v2.topic_label == "auth-transition"
    assert manifest_v2.active_memories == ["m-2"]
    assert manifest_v2.warm_memories == ["m-1"]
    assert len(manifest_v2.decision_log) == 1
    assert manifest_v2.decision_log[0]["action"] == "compress"
    assert manifest_v2.decision_log[0]["memory"] == "m-1"

    assert vm.get_version("v-nonexistent") is None
    assert vm.get_branch_history("missing-branch") == []

    history = vm.get_branch_history("main")
    assert [item.version_id for item in history] == [v1, v1_dup, v2]


def test_rollback_syncs_sqlite_chromadb_tokens_and_head(
    db_session: Session,
    blob_store: BlobStore,
    vector_store: VectorStore,
    mock_provider: MockModelProvider,
) -> None:
    logger = DecisionLogger(session=db_session, current_turn=1)
    compressor = Compressor(provider=mock_provider, blob_store=blob_store)
    vm = VersionManager(
        session=db_session,
        vector_store=vector_store,
        blob_store=blob_store,
        logger=logger,
        provider=mock_provider,
    )

    m1 = _seed_memory(
        db_session,
        blob_store,
        vector_store,
        mock_provider,
        "m-db",
        "PostgreSQL 16 runs on port 5432 with JSONB columns and strict ACID guarantees.",
        created_turn=1,
        tier=MemoryTier.HOT,
    )
    m2 = _seed_memory(
        db_session,
        blob_store,
        vector_store,
        mock_provider,
        "m-auth",
        "Authentication uses JWT tokens signed with RS256 and 900 second expiry via JWKS.",
        created_turn=2,
        tier=MemoryTier.HOT,
    )
    m3 = _seed_memory(
        db_session,
        blob_store,
        vector_store,
        mock_provider,
        "m-old",
        "Initial repository setup note for local development.",
        created_turn=1,
        tier=MemoryTier.HOT,
    )
    m1_raw_tokens = m1.token_count

    # Compress m2 to WARM and evict m3 to COLD for snapshot v1
    comp_m2 = compressor.compress_with_stats("m-auth")
    m2.tier = MemoryTier.WARM.value
    m2.token_count = comp_m2.summary_tokens
    vector_store.update_tier("m-auth", MemoryTier.WARM)

    m3.tier = MemoryTier.COLD.value
    vector_store.update_tier("m-old", MemoryTier.COLD)
    db_session.commit()

    v1 = vm.commit_version(
        active_ids=["m-db"],
        warm_ids=["m-auth"],
        decision_entries=[],
        branch_id="main",
        parent_version=None,
    )

    # Mutate all tiers in v2: compress m1 -> WARM, page-in m3 -> HOT, add m4 -> HOT
    comp_m1 = compressor.compress_with_stats("m-db")
    m1.tier = MemoryTier.WARM.value
    m1.token_count = comp_m1.summary_tokens
    vector_store.update_tier("m-db", MemoryTier.WARM)

    m2.tier = MemoryTier.COLD.value
    vector_store.update_tier("m-auth", MemoryTier.COLD)

    m3.tier = MemoryTier.HOT.value
    vector_store.update_tier("m-old", MemoryTier.HOT)

    m4 = _seed_memory(
        db_session,
        blob_store,
        vector_store,
        mock_provider,
        "m-future",
        "Kubernetes deployment manifest uses rolling updates.",
        created_turn=5,
        tier=MemoryTier.HOT,
    )
    db_session.commit()

    v2 = vm.commit_version(
        active_ids=["m-old", "m-future"],
        warm_ids=["m-db"],
        decision_entries=[],
        branch_id="main",
        parent_version=v1,
    )
    assert vm.get_head("main") == v2

    # Roll back to v1
    logger.set_turn(5)
    restored = vm.rollback_to_version(v1)
    assert restored.version_id == v1
    assert vm.active_branch == "main"
    assert vm.get_head("main") == v1
    assert vm.active_version_id == v1

    db_session.refresh(m1)
    db_session.refresh(m2)
    db_session.refresh(m3)
    db_session.refresh(m4)

    assert m1.tier == MemoryTier.HOT.value
    assert m1.token_count == m1_raw_tokens
    assert m2.tier == MemoryTier.WARM.value
    assert m2.token_count == comp_m2.summary_tokens
    assert m3.tier == MemoryTier.COLD.value
    assert m4.tier == MemoryTier.ARCHIVE.value

    # Verify ChromaDB metadata matches SQLite tiers
    assert vector_store.get_memory("m-db")["metadata"]["tier"] == "HOT"
    assert vector_store.get_memory("m-auth")["metadata"]["tier"] == "WARM"
    assert vector_store.get_memory("m-old")["metadata"]["tier"] == "COLD"
    assert vector_store.get_memory("m-future")["metadata"]["tier"] == "ARCHIVE"

    rollback_logs = logger.get_logs(action=DecisionAction.ROLLBACK)
    assert len(rollback_logs) == 1
    assert v1 in rollback_logs[0].reason

    with pytest.raises(KeyError):
        vm.rollback_to_version("v-does-not-exist")


def test_losslessness_replay_and_diff(
    db_session: Session,
    blob_store: BlobStore,
    vector_store: VectorStore,
    mock_provider: MockModelProvider,
) -> None:
    """Section 1.7 Property 1: replay 20 turns, snapshot every 10 turns, rollback reproduces exact state."""
    turns_messages = [
        ("database", "PostgreSQL 16 chosen for JSONB indexing, port 5432, and ACID guarantees."),
        ("compliance", "HIPAA requires AES-256 encryption at rest and 90 day KMS key rotation."),
        ("auth", "REST endpoints verify JWT tokens signed with RS256 and 900s expiry."),
        ("frontend", "Web client uses React 19 with Vite 6 and CSS transparency panels."),
        ("cache", "Redis 7 caches session tokens with 300s TTL and volatile-lru policy."),
        ("devops", "Multi-stage Docker build uses Python slim base images and non-root users."),
        ("devops", "Kubernetes deployment manifests include liveness and readiness probes."),
        ("devops", "Nginx terminates TLS 1.3 and forwards WebSocket upgrades to backend."),
        ("devops", "Terraform manages VPC subnets, NAT gateways, and remote state locks."),
        ("devops", "GitHub Actions runs pytest and builds immutable container digests."),
        ("testing", "Pytest fixtures isolate SQLite files and deterministic mock providers."),
        ("testing", "Parameterized boundary tests enforce coverage thresholds above 90 percent."),
        ("testing", "Offline benchmark harness tracks latency variance across 200 turns."),
        ("testing", "Integration tests clean up ChromaDB handles on Windows reliably."),
        ("testing", "Regression guards prevent silent tier-flip regressions on refactor."),
        ("drift", "What homemade pasta recipe pairs best with roasted garlic and basil?"),
        ("drift", "Which mountain hiking trails stay dry when coastal weather shifts?"),
        ("recall_db", "Recall: Which primary database did we select and why PostgreSQL JSONB ACID?"),
        ("recall_auth", "Recall: How do API endpoints verify JWT authentication with RS256?"),
        ("devops", "Confirm final Docker container release readiness after checks pass."),
    ]

    logger = DecisionLogger(session=db_session, current_turn=1)
    vm = VersionManager(
        session=db_session,
        vector_store=vector_store,
        blob_store=blob_store,
        logger=logger,
        provider=mock_provider,
    )

    snapshots: dict[int, dict[str, object]] = {}
    tight_budget = 360

    for turn_idx, (topic, msg) in enumerate(turns_messages, start=1):
        res = process_turn(
            user_message=msg,
            turn=turn_idx,
            provider=mock_provider,
            session=db_session,
            vector_store=vector_store,
            blob_store=blob_store,
            logger=logger,
            token_budget=tight_budget,
            topic_label=topic,
            version_manager=vm,
        )
        assert res.version_id is not None

        if turn_idx in (10, 20):
            hot_ids = sorted(m.memory_id for m in res.memory_state if m.tier == MemoryTier.HOT)
            warm_ids = sorted(m.memory_id for m in res.memory_state if m.tier == MemoryTier.WARM)
            cold_ids = sorted(m.memory_id for m in res.memory_state if m.tier == MemoryTier.COLD)
            hot_texts = {mid: blob_store.load(mid)["raw_text"] for mid in hot_ids}
            warm_texts = {
                mid: (blob_store.load(mid).get("summary") or blob_store.load(mid)["raw_text"])
                for mid in warm_ids
            }
            reconstructed_live = vm.reconstruct_context(
                res.version_id,
                user_message="snapshot-probe",
                provider=mock_provider,
            )
            snapshots[turn_idx] = {
                "version_id": res.version_id,
                "hot_ids": hot_ids,
                "warm_ids": warm_ids,
                "cold_ids": cold_ids,
                "hot_texts": hot_texts,
                "warm_texts": warm_texts,
                "prompt": reconstructed_live.assembled_prompt,
            }

    assert snapshots[10]["hot_ids"] != snapshots[20]["hot_ids"]

    # Roll back from turn 20 to turn 10 and verify byte-identical reconstruction
    v10 = str(snapshots[10]["version_id"])
    vm.rollback_to_version(v10)

    all_mems = db_session.scalars(select(Memory)).all()
    rolled_hot = sorted(m.memory_id for m in all_mems if m.tier == MemoryTier.HOT.value)
    rolled_warm = sorted(m.memory_id for m in all_mems if m.tier == MemoryTier.WARM.value)
    rolled_cold = sorted(m.memory_id for m in all_mems if m.tier == MemoryTier.COLD.value)

    assert rolled_hot == snapshots[10]["hot_ids"]
    assert rolled_warm == snapshots[10]["warm_ids"]
    assert rolled_cold == snapshots[10]["cold_ids"]

    # ChromaDB metadata matches every SQLite tier
    for mem in all_mems:
        chroma_rec = vector_store.get_memory(mem.memory_id)
        assert chroma_rec is not None
        assert chroma_rec["metadata"]["tier"] == mem.tier

    rolled_hot_texts = {mid: blob_store.load(mid)["raw_text"] for mid in rolled_hot}
    rolled_warm_texts = {
        mid: (blob_store.load(mid).get("summary") or blob_store.load(mid)["raw_text"])
        for mid in rolled_warm
    }
    assert rolled_hot_texts == snapshots[10]["hot_texts"]
    assert rolled_warm_texts == snapshots[10]["warm_texts"]

    reconstructed_after = vm.reconstruct_context(
        v10,
        user_message="snapshot-probe",
        provider=mock_provider,
    )
    assert reconstructed_after.assembled_prompt == snapshots[10]["prompt"]

    # Roll forward to turn 20 and confirm lossless recovery of turn 20 as well
    v20 = str(snapshots[20]["version_id"])
    vm.rollback_to_version(v20)
    all_mems_20 = db_session.scalars(select(Memory)).all()
    assert sorted(m.memory_id for m in all_mems_20 if m.tier == MemoryTier.HOT.value) == snapshots[20]["hot_ids"]
    assert sorted(m.memory_id for m in all_mems_20 if m.tier == MemoryTier.WARM.value) == snapshots[20]["warm_ids"]
    assert sorted(m.memory_id for m in all_mems_20 if m.tier == MemoryTier.COLD.value) == snapshots[20]["cold_ids"]


def test_branch_independence_and_validation(
    db_session: Session,
    blob_store: BlobStore,
    vector_store: VectorStore,
    mock_provider: MockModelProvider,
) -> None:
    """Section 1.7 Property 2: branching and committing on child branch never mutates parent branch."""
    logger = DecisionLogger(session=db_session, current_turn=1)
    vm = VersionManager(
        session=db_session,
        vector_store=vector_store,
        blob_store=blob_store,
        logger=logger,
        provider=mock_provider,
    )

    main_prompts = [
        ("database", "PostgreSQL 16 chosen for JSONB and ACID transactions."),
        ("auth", "JWT authentication uses RS256 keys rotated via JWKS."),
        ("frontend", "React 19 with Vite 6 powers the frontend transparency panel."),
        ("devops", "Docker containers run behind Nginx TLS 1.3 reverse proxy."),
        ("testing", "Pytest unit suite verifies scoring, eviction, and retrieval."),
        ("devops", "Terraform manages VPC subnets and remote state locking."),
    ]
    main_results = []
    for idx, (topic, msg) in enumerate(main_prompts, start=1):
        res = process_turn(
            user_message=msg,
            turn=idx,
            provider=mock_provider,
            session=db_session,
            vector_store=vector_store,
            blob_store=blob_store,
            logger=logger,
            token_budget=500,
            topic_label=topic,
            version_manager=vm,
        )
        main_results.append(res)

    main_history_before = [v.model_dump() for v in vm.get_branch_history("main")]
    main_head_before = vm.get_head("main")
    fork_version_id = main_results[2].version_id
    assert fork_version_id is not None

    with pytest.raises(KeyError):
        vm.branch_from_version("v-unknown", "new-branch")
    with pytest.raises(ValueError):
        vm.branch_from_version(fork_version_id, "   ")
    with pytest.raises(ValueError):
        vm.branch_from_version(fork_version_id, "main")

    branch_info = vm.branch_from_version(fork_version_id, "experiment")
    assert branch_info.branch_id == "experiment"
    assert branch_info.parent_version == fork_version_id
    assert vm.active_branch == "experiment"
    assert vm.get_head("experiment") == fork_version_id

    with pytest.raises(ValueError):
        vm.branch_from_version(fork_version_id, "experiment")

    # Commit 3 turns on the child branch
    child_prompts = [
        ("graphql", "Switch API gateway experiment to GraphQL federation with Apollo Router."),
        ("kafka", "Stream audit events to Kafka partitions with Avro schemas."),
        ("redis", "Cache GraphQL persisted queries in Redis cluster nodes."),
    ]
    child_results = []
    for offset, (topic, msg) in enumerate(child_prompts, start=4):
        res = process_turn(
            user_message=msg,
            turn=offset,
            provider=mock_provider,
            session=db_session,
            vector_store=vector_store,
            blob_store=blob_store,
            logger=logger,
            token_budget=500,
            topic_label=topic,
            version_manager=vm,
        )
        child_results.append(res)

    # Parent branch history and head must be completely unmutated
    main_history_after = [v.model_dump() for v in vm.get_branch_history("main")]
    assert main_history_after == main_history_before
    assert vm.get_head("main") == main_head_before

    child_history = vm.get_branch_history("experiment")
    assert len(child_history) == 3
    assert all(item.branch_id == "experiment" for item in child_history)
    assert child_history[0].parent_version == fork_version_id
    assert child_history[1].parent_version == child_history[0].version_id
    assert child_history[2].parent_version == child_history[1].version_id

    lineage = vm.get_lineage(child_history[-1].version_id)
    assert [v.version_id for v in lineage] == [
        main_results[0].version_id,
        main_results[1].version_id,
        main_results[2].version_id,
        child_results[0].version_id,
        child_results[1].version_id,
        child_results[2].version_id,
    ]


def test_pipeline_default_versioning_persists_across_sessions(
    tmp_path: Path,
    blob_store: BlobStore,
    vector_store: VectorStore,
    mock_provider: MockModelProvider,
) -> None:
    """Verify process_turn automatically commits to active branch even across new sessions."""
    db_path = tmp_path / "cross_session.db"
    engine = create_db_engine(f"sqlite:///{db_path.as_posix()}")
    init_db(engine)
    SessionFactory = sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)

    try:
        with SessionFactory() as s1:
            r1 = process_turn(
                user_message="PostgreSQL 16 is our relational datastore.",
                turn=1,
                provider=mock_provider,
                session=s1,
                vector_store=vector_store,
                blob_store=blob_store,
                token_budget=500,
                topic_label="database",
            )
            r2 = process_turn(
                user_message="JWT RS256 protects all API routes.",
                turn=2,
                provider=mock_provider,
                session=s1,
                vector_store=vector_store,
                blob_store=blob_store,
                token_budget=500,
                topic_label="auth",
            )
            assert r1.version_id is not None and r2.version_id is not None

            vm1 = VersionManager(session=s1, vector_store=vector_store, blob_store=blob_store)
            assert vm1.get_version(r2.version_id).parent_version == r1.version_id
            vm1.branch_from_version(r1.version_id, "alt")

        # Fresh session without passing version_manager explicitly should honor active branch 'alt'
        with SessionFactory() as s2:
            r3 = process_turn(
                user_message="GraphQL replaces REST endpoints on this branch.",
                turn=2,
                provider=mock_provider,
                session=s2,
                vector_store=vector_store,
                blob_store=blob_store,
                token_budget=500,
                topic_label="graphql",
            )
            vm2 = VersionManager(session=s2, vector_store=vector_store, blob_store=blob_store)
            assert vm2.active_branch == "alt"
            v3 = vm2.get_version(r3.version_id)
            assert v3 is not None
            assert v3.branch_id == "alt"
            assert v3.parent_version == r1.version_id
            assert len(vm2.get_branch_history("main")) == 2
            assert len(vm2.get_branch_history("alt")) == 1

            logs = s2.scalars(select(DecisionLog).where(DecisionLog.action == "branch")).all()
            assert len(logs) == 1
    finally:
        engine.dispose()
