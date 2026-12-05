"""Phase 2 end-to-end integration test for Git-style versioning, branching, and rollback.

Simulates:
1. A 10-turn conversation on the default ``main`` branch with tight token budget.
2. Branching from Turn 5 into a new topic branch for 3 turns.
3. Verifying ``main`` history remains completely independent and unmutated.
4. Rolling back ``main`` to Turn 5 and verifying SQLite ``memories``, ChromaDB
   ``VectorStore`` metadata, reconstructed context, and retrieval isolation
   perfectly reset to Turn 5 without corruption from the child branch.
"""

from pathlib import Path
import tempfile

from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from backend.core import DecisionLogger, VersionManager, process_turn
from backend.models.orm import DecisionLog, Memory, Version
from backend.models.schemas import MemoryTier
from backend.storage import BlobStore, VectorStore, create_db_engine, init_db
from tests.conftest import MockModelProvider


def _build_main_10_turn_script() -> list[tuple[str, str]]:
    return [
        (
            "database",
            "Architecture choice: We use PostgreSQL 16 for JSONB indexing, port 5432, and strict ACID transactions.",
        ),
        (
            "compliance",
            "Security mandate: HIPAA requires AES-256 encryption at rest and KMS key rotation every 90 days.",
        ),
        (
            "auth",
            "Authentication policy: REST endpoints validate JWT bearer tokens signed with RS256 and 900s expiry.",
        ),
        (
            "frontend",
            "Frontend decision: The web client uses React 19 with Vite 6 bundling and custom CSS variables.",
        ),
        (
            "cache",
            "Caching setup: Redis 7 caches session records with a 300s TTL and volatile-lru eviction.",
        ),
        (
            "devops",
            "Deployment setup: Multi-stage Docker build uses slim Python images and non-root container execution.",
        ),
        (
            "devops",
            "Orchestration setup: Kubernetes manifests define liveness probes, readiness probes, and HPA scaling.",
        ),
        (
            "devops",
            "Reverse proxy: Nginx terminates TLS 1.3 and forwards WebSocket upgrade headers to port 8000.",
        ),
        (
            "devops",
            "Infrastructure: Terraform provisions VPC subnets, private NAT gateways, and remote state locking.",
        ),
        (
            "devops",
            "CI pipeline: GitHub Actions runs pytest coverage checks and builds reproducible container digests.",
        ),
    ]


def _build_child_branch_3_turn_script() -> list[tuple[str, str]]:
    return [
        (
            "graphql",
            "Branch experiment: Replace REST endpoints with GraphQL Federation using Apollo Router.",
        ),
        (
            "streaming",
            "Branch experiment: Publish real-time audit events through Apache Kafka with Avro schemas.",
        ),
        (
            "search",
            "Branch experiment: Index GraphQL persisted queries in Elasticsearch with custom analyzers.",
        ),
    ]


def run_phase2_simulation() -> None:
    """Run the 10-turn + 3-turn branch + Turn-5 rollback verification."""
    tight_budget = 200
    main_script = _build_main_10_turn_script()
    branch_script = _build_child_branch_3_turn_script()
    assert len(main_script) == 10
    assert len(branch_script) == 3

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        root = Path(tmp_dir)
        db_path = root / "memos_phase2.db"
        engine = create_db_engine(f"sqlite:///{db_path.as_posix()}")
        init_db(engine)
        SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)

        blob_store = BlobStore(base_dir=root / "blobs")
        vector_store = VectorStore(
            persist_directory=root / "chroma",
            collection_name="phase2_integration",
        )
        provider = MockModelProvider()

        with SessionLocal() as session:
            logger = DecisionLogger(session=session, current_turn=1)
            vm = VersionManager(
                session=session,
                vector_store=vector_store,
                blob_store=blob_store,
                logger=logger,
                provider=provider,
            )

            main_results = []
            turn5_snapshot: dict[str, object] = {}

            # 1. Run 10 turns on 'main'
            for turn_idx, (topic_label, user_msg) in enumerate(main_script, start=1):
                res = process_turn(
                    user_message=user_msg,
                    turn=turn_idx,
                    provider=provider,
                    session=session,
                    vector_store=vector_store,
                    blob_store=blob_store,
                    logger=logger,
                    token_budget=tight_budget,
                    topic_label=topic_label,
                    version_manager=vm,
                )
                assert res.version_id is not None
                assert res.token_stats.prompt_tokens <= tight_budget
                main_results.append(res)

                if turn_idx == 5:
                    all_mems_t5 = session.scalars(select(Memory)).all()
                    hot_t5 = sorted(m.memory_id for m in all_mems_t5 if m.tier == MemoryTier.HOT.value)
                    warm_t5 = sorted(m.memory_id for m in all_mems_t5 if m.tier == MemoryTier.WARM.value)
                    cold_t5 = sorted(m.memory_id for m in all_mems_t5 if m.tier == MemoryTier.COLD.value)
                    assert len(warm_t5) + len(cold_t5) >= 1, (
                        "Expected Turn 5 to already exercise tiered memory (WARM/COLD) under tight budget."
                    )
                    turn5_snapshot = {
                        "version_id": res.version_id,
                        "hot_ids": hot_t5,
                        "warm_ids": warm_t5,
                        "cold_ids": cold_t5,
                        "hot_texts": {mid: blob_store.load(mid)["raw_text"] for mid in hot_t5},
                        "warm_texts": {
                            mid: (blob_store.load(mid).get("summary") or blob_store.load(mid)["raw_text"])
                            for mid in warm_t5
                        },
                        "reconstructed_prompt": vm.reconstruct_context(
                            res.version_id,
                            user_message="turn5-checkpoint",
                            provider=provider,
                        ).assembled_prompt,
                    }

            main_history_before_branch = [v.model_dump() for v in vm.get_branch_history("main")]
            assert len(main_history_before_branch) == 10
            assert vm.active_branch == "main"
            assert vm.get_head("main") == main_results[-1].version_id

            # Verify state actually evolved between turn 5 and turn 10
            turn10_hot = sorted(m.memory_id for m in main_results[-1].memory_state if m.tier == MemoryTier.HOT)
            assert turn10_hot != turn5_snapshot["hot_ids"]

            # 2. Branch from Turn 5 into a new topic for 3 turns
            turn5_version_id = str(turn5_snapshot["version_id"])
            branch_info = vm.branch_from_version(turn5_version_id, "alt_graphql")
            assert branch_info.branch_id == "alt_graphql"
            assert vm.active_branch == "alt_graphql"
            assert vm.get_head("alt_graphql") == turn5_version_id

            child_results = []
            for offset, (topic_label, user_msg) in enumerate(branch_script, start=6):
                res = process_turn(
                    user_message=user_msg,
                    turn=offset,
                    provider=provider,
                    session=session,
                    vector_store=vector_store,
                    blob_store=blob_store,
                    logger=logger,
                    token_budget=tight_budget,
                    topic_label=topic_label,
                    version_manager=vm,
                )
                assert res.version_id is not None
                assert res.token_stats.prompt_tokens <= tight_budget
                child_results.append(res)

            child_memory_ids = {r.memory_id for r in child_results}
            main_later_memory_ids = {r.memory_id for r in main_results[5:]}
            assert len(child_memory_ids) == 3
            assert child_memory_ids.isdisjoint({r.memory_id for r in main_results[:5]})

            # Assert branch independence: 'main' history and head were never mutated
            main_history_after_branch = [v.model_dump() for v in vm.get_branch_history("main")]
            assert main_history_after_branch == main_history_before_branch
            assert vm.get_head("main") == main_results[-1].version_id

            child_history = vm.get_branch_history("alt_graphql")
            assert len(child_history) == 3
            assert child_history[0].parent_version == turn5_version_id
            assert child_history[1].parent_version == child_history[0].version_id
            assert child_history[2].parent_version == child_history[1].version_id

            # 3. Roll back 'main' to Turn 5 and verify state resets without child corruption
            rolled = vm.rollback_to_version(turn5_version_id)
            assert rolled.version_id == turn5_version_id
            assert vm.active_branch == "main"
            assert vm.get_head("main") == turn5_version_id
            assert vm.active_version_id == turn5_version_id

            all_memories = session.scalars(select(Memory)).all()
            assert len(all_memories) == 13  # 10 main + 3 child branch memories

            rolled_hot = sorted(m.memory_id for m in all_memories if m.tier == MemoryTier.HOT.value)
            rolled_warm = sorted(m.memory_id for m in all_memories if m.tier == MemoryTier.WARM.value)
            rolled_cold = sorted(m.memory_id for m in all_memories if m.tier == MemoryTier.COLD.value)
            rolled_archive = {m.memory_id for m in all_memories if m.tier == MemoryTier.ARCHIVE.value}

            assert rolled_hot == turn5_snapshot["hot_ids"]
            assert rolled_warm == turn5_snapshot["warm_ids"]
            assert rolled_cold == turn5_snapshot["cold_ids"]
            assert rolled_archive == (child_memory_ids | main_later_memory_ids)

            # Verify ChromaDB VectorStore metadata matches SQLite for all 13 memories
            for mem in all_memories:
                vec_rec = vector_store.get_memory(mem.memory_id)
                assert vec_rec is not None
                assert vec_rec["metadata"]["tier"] == mem.tier

            # Verify reconstructed context is byte-identical to Turn 5
            reconstructed_after = vm.reconstruct_context(
                turn5_version_id,
                user_message="turn5-checkpoint",
                provider=provider,
            )
            assert reconstructed_after.assembled_prompt == turn5_snapshot["reconstructed_prompt"]

            # Verify child branch history remains intact and main does not retrieve child memories
            assert len(vm.get_branch_history("alt_graphql")) == 3
            assert vm.get_head("alt_graphql") == child_results[-1].version_id

            probe_res = process_turn(
                user_message="Should we keep GraphQL Federation with Apache Kafka and Elasticsearch?",
                turn=6,
                provider=provider,
                session=session,
                vector_store=vector_store,
                blob_store=blob_store,
                logger=logger,
                token_budget=tight_budget,
                topic_label="probe",
                version_manager=vm,
            )
            paged_ids = {pf.memory_id for pf in probe_res.page_faults}
            assert paged_ids.isdisjoint(child_memory_ids), (
                f"Child branch memories leaked into main after rollback: {paged_ids & child_memory_ids}"
            )
            assert probe_res.version_id is not None
            probe_manifest = vm.get_version(probe_res.version_id)
            assert probe_manifest is not None
            assert probe_manifest.branch_id == "main"
            assert probe_manifest.parent_version == turn5_version_id

            # Verify decision_log recorded branch + rollback and versions table persisted all commits
            actions = {
                row.action.value if hasattr(row.action, "value") else str(row.action)
                for row in session.scalars(select(DecisionLog)).all()
            }
            assert {"branch", "rollback"}.issubset(actions)
            total_versions = len(session.scalars(select(Version)).all())
            assert total_versions == 14  # 10 main + 3 child + 1 post-rollback probe

        del vector_store
        engine.dispose()

        print(
            f"[PASS] Phase 2 simulation verified: 10 main commits, 3 child-branch commits "
            f"from turn 5 ({turn5_version_id}), lossless rollback to turn 5 "
            f"({len(rolled_hot)} HOT, {len(rolled_warm)} WARM, {len(rolled_cold)} COLD, "
            f"{len(rolled_archive)} ARCHIVE isolated), zero cross-branch leakage."
        )


def test_phase2_branch_and_rollback_simulation() -> None:
    """Pytest entrypoint for Phase 2 integration test."""
    run_phase2_simulation()


if __name__ == "__main__":
    run_phase2_simulation()
