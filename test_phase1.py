"""Phase 1 end-to-end integration test simulating a 30-turn conversation.

Verifies without any external API calls:
1. Tight TOKEN_BUDGET compliance on every single turn (assembled prompt <= budget).
2. Natural HOT -> WARM -> COLD lifecycle transitions as topics shift.
3. Non-cascading compression preserving raw_text in BlobStore.
4. Hard pin protection across all 30 turns.
5. Semantic Page Fault recovery of evicted COLD memories on recall turns
   and negative-control behavior on unrelated drift turns.
6. Full persistence of `memories` and `decision_log` tables in SQLite.
"""

from pathlib import Path
import tempfile

from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from backend.core import DecisionLogger, pin_memory, process_turn
from backend.models.orm import DecisionLog, Memory
from backend.models.schemas import MemoryTier
from backend.storage import BlobStore, VectorStore, create_db_engine, init_db
from tests.conftest import MockModelProvider


def _build_30_turn_script() -> list[tuple[str, str]]:
    """Return 30 scripted (topic_label, user_message) turns across topic shifts."""
    return [
        # Turns 1-6: Core software architecture (planted facts)
        (
            "database",
            "Architecture decision: We chose PostgreSQL 16 as our primary database because we need JSONB indexing, port 5432, and strict ACID transactions across all microservices.",
        ),
        (
            "compliance",
            "Mandatory security policy: HIPAA compliance requires AES-256 encryption at rest and KMS key rotation every 90 days for every patient table in storage.",
        ),
        (
            "auth",
            "Authentication design: All REST API endpoints verify JWT bearer tokens signed with RS256 and a 900 second expiry fetched from our JWKS endpoint.",
        ),
        (
            "frontend",
            "Frontend stack decision: The web client uses React 19 with Vite 6 bundling and custom CSS variables for the memory transparency sidebar.",
        ),
        (
            "cache",
            "Caching layer decision: Redis 7 caches session metadata with a 300 second TTL and volatile-lru eviction policy.",
        ),
        (
            "database",
            "Database schema note: Alembic handles SQL migration scripts automatically before startup and maintains versioned table revisions.",
        ),
        # Turns 7-14: Topic shift 1 -> DevOps / Docker / CI-CD
        (
            "devops",
            "Now shifting to deployment: configure a multi-stage Docker build for the Python API container using slim base images and non-root user permissions.",
        ),
        (
            "devops",
            "For container orchestration, write Kubernetes deployment manifests with liveness probes, readiness probes, and horizontal pod autoscaling thresholds.",
        ),
        (
            "devops",
            "Configure Nginx as the reverse proxy terminating TLS 1.3 and forwarding WebSocket upgrade headers to the backend service port.",
        ),
        (
            "devops",
            "Set up Terraform modules for VPC subnets, private NAT gateways, and remote state locking so infrastructure changes stay auditable.",
        ),
        (
            "devops",
            "Add a GitHub Actions CI pipeline that runs linting, static type checks, and builds reproducible container image digests on every pull request.",
        ),
        (
            "devops",
            "Tune Kubernetes resource requests and limits so container CPU throttling never spikes tail latency during rolling deployments.",
        ),
        (
            "devops",
            "Configure centralized structured JSON logging in Nginx and container stdout collectors for automated deployment rollback alerts.",
        ),
        (
            "devops",
            "Automate staging deployment smoke checks in CI before promoting container tags to production clusters.",
        ),
        # Turns 15-22: Topic shift 2 -> Unit Testing & Benchmark Harness
        (
            "testing",
            "Moving to quality assurance: structure pytest fixtures with isolated temporary SQLite databases and deterministic mock providers.",
        ),
        (
            "testing",
            "Write parameterized unit test fixtures verifying edge-case boundary conditions and coverage reporting thresholds above 90 percent.",
        ),
        (
            "testing",
            "Build an offline benchmark harness in pytest to measure latency variance, assertion stability, and fixture setup overhead.",
        ),
        (
            "testing",
            "Ensure every integration test fixture tears down temporary directories cleanly and validates schema constraints with strict assertions.",
        ),
        (
            "testing",
            "Add regression guards in pytest so refactoring helper modules cannot break existing mock assertions or fixture isolation.",
        ),
        (
            "testing",
            "Track flaky test retries and enforce deterministic seeds across all synthetic benchmark test runs.",
        ),
        (
            "testing",
            "Document how developers run unit tests and inspect coverage reports locally without external network calls.",
        ),
        (
            "testing",
            "Verify CI test parallelization keeps total pytest execution time under 15 seconds per commit.",
        ),
        # Turns 23-25: Unrelated drift negative control
        (
            "drift",
            "Completely off-topic break: what homemade pasta recipe works best with fresh basil and roasted garlic?",
        ),
        (
            "drift",
            "Also wondering about weekend hiking trails near mountain lakes and whether rain gear is needed for the weather.",
        ),
        (
            "drift",
            "Lastly, which acoustic guitar strings last longest when traveling in humid coastal weather?",
        ),
        # Turns 26-28: Recall questions triggering Semantic Page Faults
        (
            "recall_database",
            "Recall check: Which primary database did we select earlier and why PostgreSQL with JSONB and ACID?",
        ),
        (
            "recall_auth",
            "Recall check: How do our API endpoints verify JWT authentication and RS256 token signing?",
        ),
        (
            "recall_frontend",
            "Recall check: What React frontend stack and Vite bundler did we pick earlier for the UI?",
        ),
        # Turns 29-30: Final verification turns
        (
            "testing",
            "Summarize how our pytest coverage fixtures and deployment checks wrap up the release.",
        ),
        (
            "devops",
            "Confirm final Docker container release readiness after all checks pass.",
        ),
    ]


def run_phase1_simulation() -> None:
    """Execute the 30-turn Phase 1 simulation and verify all lifecycle invariants."""
    tight_budget = 420
    turns_script = _build_30_turn_script()
    assert len(turns_script) == 30

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        root = Path(tmp_dir)
        db_path = root / "memos_phase1.db"
        engine = create_db_engine(f"sqlite:///{db_path.as_posix()}")
        init_db(engine)
        SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)

        blob_store = BlobStore(base_dir=root / "blobs")
        vector_store = VectorStore(
            persist_directory=root / "chroma",
            collection_name="phase1_integration",
        )
        provider = MockModelProvider()

        seen_tiers_by_memory: dict[str, list[str]] = {}
        pinned_memory_id: str | None = None
        db_memory_id: str | None = None
        auth_memory_id: str | None = None
        frontend_memory_id: str | None = None
        results = []

        with SessionLocal() as session:
            logger = DecisionLogger(session=session, current_turn=1)

            for turn_idx, (topic_label, user_msg) in enumerate(turns_script, start=1):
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
                )
                results.append(res)

                # Strict budget compliance on every single turn
                assert res.token_stats.prompt_tokens <= tight_budget, (
                    f"Turn {turn_idx} exceeded tight budget: "
                    f"{res.token_stats.prompt_tokens} > {tight_budget}"
                )
                assert (
                    provider.count_tokens(res.assembled_prompt)
                    == res.token_stats.prompt_tokens
                    <= tight_budget
                )

                if turn_idx == 1:
                    db_memory_id = res.memory_id
                elif turn_idx == 2:
                    pinned_memory_id = res.memory_id
                    pin_memory(
                        session=session,
                        memory_id=pinned_memory_id,
                        turn=turn_idx,
                        logger=logger,
                        reason="Pin mandatory HIPAA AES-256 compliance constraint.",
                    )
                elif turn_idx == 3:
                    auth_memory_id = res.memory_id
                elif turn_idx == 4:
                    frontend_memory_id = res.memory_id

                # Record tier trajectory for every memory observed so far
                for mem in res.memory_state:
                    tier_str = mem.tier.value if isinstance(mem.tier, MemoryTier) else str(mem.tier)
                    history = seen_tiers_by_memory.setdefault(mem.memory_id, [])
                    if not history or history[-1] != tier_str:
                        history.append(tier_str)

                # Drift turns (23-25) must not falsely page-in planted technical memories
                if turn_idx in (23, 24, 25):
                    fault_ids = {pf.memory_id for pf in res.page_faults}
                    assert db_memory_id not in fault_ids
                    assert auth_memory_id not in fault_ids
                    assert frontend_memory_id not in fault_ids

                # Verify pinned memory stays HOT on every turn after being pinned
                if pinned_memory_id is not None and turn_idx >= 3:
                    pinned_state = next(
                        m for m in res.memory_state if m.memory_id == pinned_memory_id
                    )
                    assert pinned_state.pinned is True
                    assert pinned_state.tier == MemoryTier.HOT
                elif turn_idx == 2 and pinned_memory_id is not None:
                    pinned_db_row = session.get(Memory, pinned_memory_id)
                    assert pinned_db_row is not None and pinned_db_row.pinned is True

            # Verify Recall Turns (26-28) triggered Semantic Page Faults and recovered facts
            recall_db_res = results[25]
            recall_auth_res = results[26]
            recall_fe_res = results[27]

            assert any(pf.memory_id == db_memory_id for pf in recall_db_res.page_faults), (
                f"Expected Semantic Page Fault for PostgreSQL memory on Turn 26, got {recall_db_res.page_faults}"
            )
            assert "PostgreSQL" in recall_db_res.assembled_prompt
            assert "PostgreSQL" in recall_db_res.response

            assert any(pf.memory_id == auth_memory_id for pf in recall_auth_res.page_faults), (
                f"Expected Semantic Page Fault for JWT auth memory on Turn 27, got {recall_auth_res.page_faults}"
            )
            assert "JWT" in recall_auth_res.assembled_prompt
            assert "JWT" in recall_auth_res.response

            assert any(pf.memory_id == frontend_memory_id for pf in recall_fe_res.page_faults), (
                f"Expected Semantic Page Fault for React frontend memory on Turn 28, got {recall_fe_res.page_faults}"
            )
            assert "React" in recall_fe_res.assembled_prompt
            assert "React" in recall_fe_res.response

            # Verify token savings in later turns vs full history
            assert results[-1].token_stats.tokens_saved > 0

        # Verify HOT -> WARM -> COLD lifecycle transitions occurred
        hot_warm_cold_memories = [
            mid
            for mid, path in seen_tiers_by_memory.items()
            if "HOT" in path and "WARM" in path and "COLD" in path
        ]
        assert len(hot_warm_cold_memories) >= 1, (
            f"Expected at least one memory to traverse HOT -> WARM -> COLD; trajectories={seen_tiers_by_memory}"
        )

        # Verify raw_text remained intact in BlobStore for every single stored memory
        with SessionLocal() as verify_session:
            all_memories = verify_session.scalars(select(Memory)).all()
            assert len(all_memories) == 30

            for mem in all_memories:
                blob = blob_store.load(mem.memory_id)
                assert blob["raw_text"] and len(blob["raw_text"]) > 0

            pinned_row = verify_session.get(Memory, pinned_memory_id)
            assert pinned_row is not None
            assert pinned_row.pinned is True
            assert pinned_row.tier == MemoryTier.HOT.value

            # Verify decision_log persistence in fresh SQLite session
            logs = verify_session.scalars(select(DecisionLog).order_by(DecisionLog.id.asc())).all()
            actions_seen = {
                row.action.value if hasattr(row.action, "value") else str(row.action)
                for row in logs
            }
            assert {"pin", "compress", "evict", "page_in"}.issubset(actions_seen), (
                f"Missing expected lifecycle actions in decision_log: {actions_seen}"
            )
            for row in logs:
                assert row.reason and len(row.reason.strip()) > 5
                assert row.timestamp
                assert 1 <= row.turn <= 30
                if row.memory_id == pinned_memory_id:
                    act = row.action.value if hasattr(row.action, "value") else str(row.action)
                    assert act not in ("compress", "evict", "force_evict")

        # Release ChromaDB handle before temp cleanup on Windows
        del vector_store
        engine.dispose()

        print(
            f"[PASS] Phase 1 30-turn simulation verified: "
            f"{len(hot_warm_cold_memories)} memories traversed HOT->WARM->COLD, "
            f"max prompt tokens={max(r.token_stats.prompt_tokens for r in results)}/{tight_budget}, "
            f"last-turn tokens saved={results[-1].token_stats.tokens_saved}, "
            f"decision_log entries={len(logs)}."
        )


def test_phase1_30_turn_simulation() -> None:
    """Pytest entrypoint for Phase 1 integration test."""
    run_phase1_simulation()


if __name__ == "__main__":
    run_phase1_simulation()
