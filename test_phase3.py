"""Phase 3 end-to-end API integration test using FastAPI TestClient.

Simulates an HTTP-driven workflow without external API calls:
1. Send 3 chat messages via POST /chat/message.
2. Fetch memory state via GET /memory/state.
3. Pin a memory via POST /memory/{id}/pin.
4. Exercise force-evict (ARCHIVE), force-restore (HOT), and WARM verbatim expand.
5. Inspect version timeline (GET /versions, GET /versions/{id}), branch
   (POST /versions/{id}/branch), and verify lossless rollback (POST /versions/{id}/rollback).
6. Verify strict Pydantic validation (422), 404 handling, 409 conflicts, and CORS headers.
"""

from pathlib import Path
import tempfile

from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event, inspect
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.api.deps import (
    get_blob_store,
    get_db,
    get_model_provider,
    get_token_budget,
    get_vector_store,
)
from backend.main import app
from backend.storage.blob_store import BlobStore
from backend.storage.db import _configure_sqlite_pragmas, init_db
from backend.storage.vector_store import VectorStore
from tests.conftest import MockModelProvider


def run_phase3_simulation() -> None:
    """Execute the full HTTP-driven Phase 3 API workflow."""
    tight_budget = 210

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        root = Path(tmp_dir)
        db_path = root / "memos_phase3.db"
        engine = create_engine(
            f"sqlite:///{db_path.as_posix()}",
            connect_args={"check_same_thread": False, "timeout": 30},
            poolclass=StaticPool,
            future=True,
        )
        event.listen(engine, "connect", _configure_sqlite_pragmas)
        init_db(engine)
        TestingSessionLocal = sessionmaker(
            autocommit=False, autoflush=False, bind=engine, future=True
        )

        blob_store = BlobStore(base_dir=root / "blobs")
        vector_store = VectorStore(
            persist_directory=root / "chroma",
            collection_name="phase3_api_test",
        )
        provider = MockModelProvider()

        def override_get_db():
            db = TestingSessionLocal()
            try:
                yield db
            except Exception:
                db.rollback()
                raise
            finally:
                db.close()

        app.state.db_engine = engine
        app.state.session_factory = TestingSessionLocal
        app.state.blob_store = blob_store
        app.state.vector_store = vector_store
        app.state.provider = provider
        app.state.token_budget = tight_budget
        app.state.last_reference_memory_id = None

        app.dependency_overrides[get_db] = override_get_db
        app.dependency_overrides[get_blob_store] = lambda: blob_store
        app.dependency_overrides[get_vector_store] = lambda: vector_store
        app.dependency_overrides[get_model_provider] = lambda: provider
        app.dependency_overrides[get_token_budget] = lambda: tight_budget

        try:
            with TestClient(app) as client:
                # 0. Verify DB initialization on startup and CORS headers
                tables = set(inspect(engine).get_table_names())
                assert {"memories", "versions", "decision_log", "branch_states"}.issubset(tables)

                health_resp = client.get(
                    "/health",
                    headers={"Origin": "http://localhost:5173"},
                )
                assert health_resp.status_code == 200
                assert health_resp.json()["status"] == "ok"
                assert health_resp.headers.get("access-control-allow-origin") == "*"

                # 1. Send 3 chat messages via POST /chat/message
                turn_payloads = [
                    {
                        "message": (
                            "Architecture decision: We chose PostgreSQL 16 for JSONB "
                            "indexing, port 5432, and strict ACID transactions."
                        ),
                        "topic_label": "database",
                    },
                    {
                        "message": (
                            "Security policy: HIPAA compliance requires AES-256 encryption "
                            "at rest and KMS key rotation every 90 days."
                        ),
                        "topic_label": "compliance",
                    },
                    {
                        "message": (
                            "Authentication policy: REST endpoints validate JWT bearer "
                            "tokens signed with RS256 and 900s expiry."
                        ),
                        "topic_label": "auth",
                    },
                ]

                chat_responses = []
                for idx, payload in enumerate(turn_payloads, start=1):
                    resp = client.post("/chat/message", json=payload)
                    assert resp.status_code == 200, resp.text
                    data = resp.json()
                    assert data["turn"] == idx
                    assert isinstance(data["reply"], str) and len(data["reply"]) > 0
                    assert data["branch_id"] == "main"
                    assert data["version_id"] is not None
                    assert data["token_stats"]["prompt_tokens"] <= tight_budget
                    assert data["token_stats"]["token_budget"] == tight_budget
                    assert isinstance(data["page_faults"], list)
                    assert isinstance(data["decision_log"], list)
                    chat_responses.append(data)

                mem1_id = chat_responses[0]["memory_id"]
                mem3_id = chat_responses[2]["memory_id"]
                v2_id = chat_responses[1]["version_id"]
                v3_id = chat_responses[2]["version_id"]

                # 2. Fetch state via GET /memory/state
                state_resp = client.get("/memory/state")
                assert state_resp.status_code == 200, state_resp.text
                state_data = state_resp.json()
                assert state_data["total_count"] == 3
                assert state_data["active_branch"] == "main"
                assert state_data["current_turn"] == 3
                by_id = {item["memory_id"]: item for item in state_data["memories"]}
                assert set(by_id.keys()) == {r["memory_id"] for r in chat_responses}
                assert by_id[mem1_id]["topic"] == "database"
                assert isinstance(by_id[mem1_id]["score"], float)
                assert by_id[mem1_id]["tier"] in {"HOT", "WARM", "COLD", "ARCHIVE"}

                # 3. Pin a memory via POST /memory/{id}/pin
                pin_resp = client.post(f"/memory/{mem1_id}/pin")
                assert pin_resp.status_code == 200, pin_resp.text
                pin_data = pin_resp.json()
                assert pin_data["memory"]["memory_id"] == mem1_id
                assert pin_data["memory"]["pinned"] is True
                assert pin_data["decision"]["action"] == "pin"

                state_after_pin = client.get("/memory/state").json()
                pinned_item = next(
                    item for item in state_after_pin["memories"] if item["memory_id"] == mem1_id
                )
                assert pinned_item["pinned"] is True

                # 4. Force-evict to ARCHIVE and force-restore to HOT
                evict_resp = client.post(f"/memory/{mem3_id}/evict")
                assert evict_resp.status_code == 200, evict_resp.text
                evict_data = evict_resp.json()
                assert evict_data["memory"]["tier"] == "ARCHIVE"
                assert evict_data["decision"]["action"] == "force_evict"

                restore_resp = client.post(f"/memory/{mem3_id}/restore")
                assert restore_resp.status_code == 200, restore_resp.text
                restore_data = restore_resp.json()
                assert restore_data["memory"]["tier"] == "HOT"
                assert restore_data["decision"]["action"] == "restore"

                # 5. Send 2 more DevOps turns so budget triggers WARM/COLD and test /expand
                for msg in (
                    "Deployment setup: Multi-stage Docker build uses slim Python images and non-root containers.",
                    "Orchestration setup: Kubernetes manifests define liveness probes and HPA scaling.",
                ):
                    extra_resp = client.post(
                        "/chat/message",
                        json={"message": msg, "topic_label": "devops"},
                    )
                    assert extra_resp.status_code == 200, extra_resp.text

                mid_state = client.get("/memory/state").json()
                # Pinned memory 1 must still be HOT
                mem1_state = next(m for m in mid_state["memories"] if m["memory_id"] == mem1_id)
                assert mem1_state["pinned"] is True
                assert mem1_state["tier"] == "HOT"

                warm_or_any = next(
                    (m for m in mid_state["memories"] if m["tier"] == "WARM"),
                    mid_state["memories"][0],
                )
                expand_resp = client.get(f"/memory/{warm_or_any['memory_id']}/expand")
                assert expand_resp.status_code == 200, expand_resp.text
                expand_data = expand_resp.json()
                assert expand_data["memory_id"] == warm_or_any["memory_id"]
                assert "User:" in expand_data["raw_text"]

                # 6. Version timeline + inspection + branching + rollback
                versions_resp = client.get("/versions")
                assert versions_resp.status_code == 200, versions_resp.text
                versions_data = versions_resp.json()
                assert versions_data["branch_id"] == "main"
                assert len(versions_data["versions"]) == 5

                inspect_resp = client.get(f"/versions/{v2_id}")
                assert inspect_resp.status_code == 200, inspect_resp.text
                manifest_v2 = inspect_resp.json()
                assert manifest_v2["version_id"] == v2_id
                assert manifest_v2["parent_version"] == chat_responses[0]["version_id"]
                assert manifest_v2["branch_id"] == "main"
                assert isinstance(manifest_v2["active_memories"], list)

                # Branch from v3 and commit a turn on the child branch
                branch_resp = client.post(
                    f"/versions/{v3_id}/branch",
                    json={"new_branch_id": "feature_graphql"},
                )
                assert branch_resp.status_code == 201, branch_resp.text
                branch_data = branch_resp.json()
                assert branch_data["branch"]["branch_id"] == "feature_graphql"
                assert branch_data["forked_from_version"] == v3_id

                child_chat = client.post(
                    "/chat/message",
                    json={
                        "message": "Experiment: Evaluate GraphQL Federation with Apollo Router.",
                        "branch_id": "feature_graphql",
                        "topic_label": "graphql",
                    },
                )
                assert child_chat.status_code == 200, child_chat.text
                assert child_chat.json()["branch_id"] == "feature_graphql"
                child_mem_id = child_chat.json()["memory_id"]

                # Main branch history remains unmutated at 5 commits
                main_timeline = client.get("/versions", params={"branch_id": "main"}).json()
                assert len(main_timeline["versions"]) == 5

                # Rollback to v2 on main and verify state resets cleanly
                rollback_resp = client.post(f"/versions/{v2_id}/rollback")
                assert rollback_resp.status_code == 200, rollback_resp.text
                rollback_data = rollback_resp.json()
                assert rollback_data["rolled_back_to"]["version_id"] == v2_id
                assert rollback_data["active_branch"] == "main"

                rolled_state = client.get("/memory/state").json()
                assert rolled_state["active_branch"] == "main"
                rolled_by_id = {m["memory_id"]: m for m in rolled_state["memories"]}
                for hot_id in manifest_v2["active_memories"]:
                    assert rolled_by_id[hot_id]["tier"] == "HOT"
                for warm_id in manifest_v2["warm_memories"]:
                    assert rolled_by_id[warm_id]["tier"] == "WARM"
                assert rolled_by_id[child_mem_id]["tier"] == "ARCHIVE"

                versions_after_rb = client.get("/versions").json()
                assert versions_after_rb["head_version_id"] == v2_id

                # 7. Validation & error handling checks
                assert client.post("/chat/message", json={"message": "   "}).status_code == 422
                assert (
                    client.post(f"/versions/{v2_id}/branch", json={"new_branch_id": "  "}).status_code
                    == 422
                )
                assert (
                    client.post(
                        f"/versions/{v2_id}/branch",
                        json={"new_branch_id": "feature_graphql"},
                    ).status_code
                    == 409
                )
                assert client.post("/memory/nonexistent-id/pin").status_code == 404
                assert client.get("/memory/nonexistent-id/expand").status_code == 404
                assert client.get("/versions/v-nonexistent").status_code == 404
                assert client.post("/versions/v-nonexistent/rollback").status_code == 404

        finally:
            app.dependency_overrides.clear()
            for attr in (
                "db_engine",
                "session_factory",
                "blob_store",
                "vector_store",
                "provider",
                "token_budget",
                "last_reference_memory_id",
            ):
                if hasattr(app.state, attr):
                    delattr(app.state, attr)
            del vector_store
            engine.dispose()

        print(
            f"[PASS] Phase 3 HTTP API simulation verified: 3+ chat turns, memory state, "
            f"pin/evict/restore/expand, branching, and lossless rollback to {v2_id}."
        )


def test_phase3_api_workflow() -> None:
    """Pytest entrypoint for Phase 3 API integration test."""
    run_phase3_simulation()


if __name__ == "__main__":
    run_phase3_simulation()
