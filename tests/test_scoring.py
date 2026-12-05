"""Unit tests for adaptive memory scoring (backend/core/memory_scorer.py)."""

from types import SimpleNamespace

import pytest

from backend.config import (
    DEFAULT_WEIGHTS,
    MAX_FREQ,
    W1_RECENCY,
    W2_FREQUENCY,
    W3_RELEVANCE,
    W4_PIN,
    ScoringWeights,
)
from backend.core.memory_scorer import (
    cosine_similarity,
    distance_to_similarity,
    score_memory,
)


def _make_memory(
    memory_id: str = "m-1",
    last_access_turn: int = 1,
    access_count: int = 1,
    pinned: bool = False,
    embedding: list[float] | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        memory_id=memory_id,
        last_access_turn=last_access_turn,
        access_count=access_count,
        pinned=pinned,
        embedding=embedding,
    )


def test_cosine_similarity_and_distance_conversion() -> None:
    assert cosine_similarity([1.0, 0.0, 0.0], [1.0, 0.0, 0.0]) == pytest.approx(1.0)
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert cosine_similarity([-1.0, 0.0], [1.0, 0.0]) == pytest.approx(-1.0)
    assert cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0

    # ChromaDB cosine distance -> clamped similarity in [0.0, 1.0]
    assert distance_to_similarity(0.0) == pytest.approx(1.0)
    assert distance_to_similarity(0.25) == pytest.approx(0.75)
    assert distance_to_similarity(1.0) == pytest.approx(0.0)
    assert distance_to_similarity(1.6) == 0.0
    assert distance_to_similarity(-0.2) == 1.0


def test_cosine_similarity_dimension_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="mismatch"):
        cosine_similarity([1.0, 0.0], [1.0, 0.0, 0.0])


def test_recency_decay_and_frequency_cap() -> None:
    query = [1.0, 0.0]
    mem = _make_memory(last_access_turn=5, access_count=0, pinned=False, embedding=[1.0, 0.0])

    # current_turn == last_access_turn -> recency = 1.0
    score_t5, bd_t5 = score_memory(mem, query, current_turn=5, weights=DEFAULT_WEIGHTS)
    assert bd_t5["recency"] == pytest.approx(1.0)
    assert bd_t5["frequency"] == pytest.approx(0.0)
    assert bd_t5["relevance"] == pytest.approx(1.0)
    assert bd_t5["pin_bonus"] == 0.0
    assert score_t5 == pytest.approx(W1_RECENCY * 1.0 + W3_RELEVANCE * 1.0)

    # 9 turns later -> recency = 1 / (1 + 9) = 0.1
    mem_freq_cap = _make_memory(
        last_access_turn=5,
        access_count=MAX_FREQ * 3,
        pinned=False,
        embedding=[1.0, 0.0],
    )
    score_t14, bd_t14 = score_memory(mem_freq_cap, query, current_turn=14, weights=DEFAULT_WEIGHTS)
    assert bd_t14["recency"] == pytest.approx(0.1)
    assert bd_t14["frequency"] == pytest.approx(1.0)
    expected = W1_RECENCY * 0.1 + W2_FREQUENCY * 1.0 + W3_RELEVANCE * 1.0
    assert score_t14 == pytest.approx(expected)


def test_pin_bonus_and_negative_cosine_clamped() -> None:
    query = [1.0, 0.0]
    mem = _make_memory(last_access_turn=1, access_count=4, pinned=True, embedding=[-1.0, 0.0])
    score, bd = score_memory(mem, query, current_turn=2, weights=DEFAULT_WEIGHTS)

    assert bd["recency"] == pytest.approx(0.5)
    assert bd["frequency"] == pytest.approx(4 / MAX_FREQ)
    assert bd["relevance"] == 0.0
    assert bd["pin_bonus"] == 1.0

    expected = W1_RECENCY * 0.5 + W2_FREQUENCY * 0.5 + W3_RELEVANCE * 0.0 + W4_PIN * 1.0
    assert score == pytest.approx(expected)


def test_custom_weights_dict_and_precomputed_relevance() -> None:
    mem = _make_memory(last_access_turn=10, access_count=2, pinned=False, embedding=None)
    custom = ScoringWeights(w1=0.10, w2=0.20, w3=0.60, w4=0.10)
    score, bd = score_memory(
        mem,
        query_embedding=[1.0, 0.0],
        current_turn=10,
        weights=custom,
        precomputed_relevance=0.80,
    )
    expected = 0.10 * 1.0 + 0.20 * (2 / MAX_FREQ) + 0.60 * 0.80
    assert score == pytest.approx(expected)
    assert bd["relevance"] == pytest.approx(0.80)

    dict_score, _ = score_memory(
        mem,
        query_embedding=[1.0, 0.0],
        current_turn=10,
        weights={"w1": 0.10, "w2": 0.20, "w3": 0.60, "w4": 0.10},
        precomputed_relevance=0.80,
    )
    assert dict_score == pytest.approx(expected)


def test_missing_embedding_raises() -> None:
    mem = _make_memory(embedding=None)
    with pytest.raises(ValueError, match="No embedding"):
        score_memory(mem, query_embedding=[1.0, 0.0], current_turn=1)
