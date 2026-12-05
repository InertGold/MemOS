"""Adaptive composite memory scorer for MemOS."""

from collections.abc import Mapping, Sequence
from typing import Any, Optional

import numpy as np

from backend.config import DEFAULT_WEIGHTS, MAX_FREQ, ScoringWeights


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity between two equal-length non-empty vectors."""
    arr_a = np.asarray(vec_a, dtype=np.float64)
    arr_b = np.asarray(vec_b, dtype=np.float64)

    if arr_a.ndim != 1 or arr_b.ndim != 1 or arr_a.size == 0:
        raise ValueError("Embeddings must be non-empty 1D vectors.")
    if arr_a.shape != arr_b.shape:
        raise ValueError(
            f"Embedding dimension mismatch: {arr_a.shape[0]} != {arr_b.shape[0]}"
        )

    norm_a = float(np.linalg.norm(arr_a))
    norm_b = float(np.linalg.norm(arr_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    raw = float(np.dot(arr_a, arr_b) / (norm_a * norm_b))
    return max(-1.0, min(1.0, raw))


def distance_to_similarity(distance: float) -> float:
    """Convert ChromaDB cosine distance (1 - similarity) and clamp to [0.0, 1.0]."""
    return max(0.0, min(1.0, 1.0 - float(distance)))


def _resolve_weights(
    weights: Optional[ScoringWeights | Mapping[str, float]],
) -> ScoringWeights:
    if weights is None:
        return DEFAULT_WEIGHTS
    if isinstance(weights, ScoringWeights):
        return weights
    if isinstance(weights, Mapping):
        return ScoringWeights(
            w1=float(weights.get("w1", weights.get("w1_recency", DEFAULT_WEIGHTS.w1))),
            w2=float(weights.get("w2", weights.get("w2_frequency", DEFAULT_WEIGHTS.w2))),
            w3=float(weights.get("w3", weights.get("w3_relevance", DEFAULT_WEIGHTS.w3))),
            w4=float(weights.get("w4", weights.get("w4_pin", DEFAULT_WEIGHTS.w4))),
        )
    return ScoringWeights(
        w1=float(weights.w1),
        w2=float(weights.w2),
        w3=float(weights.w3),
        w4=float(weights.w4),
    )


def score_memory(
    memory: Any,
    query_embedding: Sequence[float],
    current_turn: int,
    weights: Optional[ScoringWeights | Mapping[str, float]] = None,
    memory_embedding: Optional[Sequence[float]] = None,
    max_freq: int = MAX_FREQ,
    precomputed_relevance: Optional[float] = None,
) -> tuple[float, dict[str, float]]:
    """Compute composite score and component breakdown for a memory unit.

    Returns ``(score, breakdown_dict)`` where ``breakdown_dict`` contains
    ``recency``, ``frequency``, ``relevance``, and ``pin_bonus``.
    """
    if max_freq <= 0:
        raise ValueError(f"max_freq must be positive, got {max_freq}")

    w = _resolve_weights(weights)
    turn_gap = max(0, int(current_turn) - int(memory.last_access_turn))
    recency = 1.0 / (1.0 + turn_gap)

    access_count = max(0, int(memory.access_count))
    frequency = min(access_count / float(max_freq), 1.0)

    if precomputed_relevance is not None:
        relevance = max(0.0, min(1.0, float(precomputed_relevance)))
    else:
        resolved_embedding = (
            memory_embedding
            if memory_embedding is not None
            else getattr(memory, "embedding", None)
        )
        if resolved_embedding is None:
            mem_id = getattr(memory, "memory_id", "<unknown>")
            raise ValueError(
                f"No embedding supplied for memory {mem_id!r}; pass memory_embedding "
                "or precomputed_relevance."
            )
        relevance = max(0.0, min(1.0, cosine_similarity(resolved_embedding, query_embedding)))

    pin_bonus = 1.0 if bool(memory.pinned) else 0.0

    score = float(
        w.w1 * recency
        + w.w2 * frequency
        + w.w3 * relevance
        + w.w4 * pin_bonus
    )
    breakdown = {
        "recency": recency,
        "frequency": frequency,
        "relevance": relevance,
        "pin_bonus": pin_bonus,
    }
    return score, breakdown
