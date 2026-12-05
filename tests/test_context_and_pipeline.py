"""Unit tests for context_builder.py and end-to-end process_turn pipeline."""

import pytest
from sqlalchemy.orm import Session

from backend.core.context_builder import ContextMemoryItem, build_context
from backend.core.pipeline import process_turn
from backend.models.orm import Memory
from backend.storage.blob_store import BlobStore
from backend.storage.vector_store import VectorStore
from tests.conftest import MockModelProvider


def test_context_builder_exact_blueprint_order_and_budget_assertion(
    mock_provider: MockModelProvider,
) -> None:
    ctx = build_context(
        system_prompt="SYS_PROMPT_MARKER",
        hot_memories=[
            ContextMemoryItem(memory_id="h1", text="HOT_LOW_REL", relevance=0.40, created_turn=1),
            ContextMemoryItem(memory_id="h2", text="HOT_HIGH_REL", relevance=0.95, created_turn=2),
        ],
        warm_memories=[
            ContextMemoryItem(memory_id="w1", text="WARM_LOW_REL", relevance=0.20, created_turn=1),
            ContextMemoryItem(memory_id="w2", text="WARM_HIGH_REL", relevance=0.80, created_turn=2),
        ],
        paged_in_memories=[
            ContextMemoryItem(memory_id="p1", text="PAGED_IN_ITEM", relevance=0.90, created_turn=1),
        ],
        user_message="CURRENT_USER_MSG",
        provider=mock_provider,
        token_budget=2048,
    )

    prompt = ctx.assembled_prompt
    positions = [
        prompt.index("SYS_PROMPT_MARKER"),
        prompt.index("HOT_HIGH_REL"),
        prompt.index("HOT_LOW_REL"),
        prompt.index("WARM_HIGH_REL"),
        prompt.index("WARM_LOW_REL"),
        prompt.index("PAGED_IN_ITEM"),
        prompt.index("CURRENT_USER_MSG"),
    ]
    assert positions == sorted(positions)
    assert ctx.token_count == mock_provider.count_tokens(prompt)
    assert ctx.token_count <= 2048

    with pytest.raises(AssertionError, match="TOKEN_BUDGET"):
        build_context(
            system_prompt="SYS_PROMPT_MARKER",
            hot_memories=[ContextMemoryItem(memory_id="h1", text="word " * 50, relevance=0.9)],
            warm_memories=[],
            paged_in_memories=[],
            user_message="hello",
            provider=mock_provider,
            token_budget=20,
        )


def test_process_turn_dedup_and_version_hook(
    db_session: Session,
    blob_store: BlobStore,
    vector_store: VectorStore,
    mock_provider: MockModelProvider,
) -> None:
    hook_payloads: list[dict] = []

    def fake_hook(payload: dict) -> str:
        hook_payloads.append(payload)
        return f"v-turn-{payload['turn']}"

    r1 = process_turn(
        user_message="Proceed with standard deployment checklist.",
        turn=1,
        provider=mock_provider,
        session=db_session,
        vector_store=vector_store,
        blob_store=blob_store,
        token_budget=1024,
        topic_label="devops",
        version_hook=fake_hook,
    )
    assert r1.version_id == "v-turn-1"
    assert r1.token_stats.prompt_tokens <= 1024
    assert len(hook_payloads) == 1

    # Sending identical message triggers identical mock response -> content-addressed deduplication
    r2 = process_turn(
        user_message="Proceed with standard deployment checklist.",
        turn=2,
        provider=mock_provider,
        session=db_session,
        vector_store=vector_store,
        blob_store=blob_store,
        token_budget=1024,
        topic_label="devops",
        version_hook=fake_hook,
    )
    assert r2.memory_id == r1.memory_id
    assert db_session.query(Memory).count() == 1
    row = db_session.get(Memory, r1.memory_id)
    assert row is not None
    assert row.access_count == 2
    assert row.last_access_turn == 2
