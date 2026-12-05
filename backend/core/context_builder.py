"""Prompt context builder assembling active, compressed, and paged-in memories."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from backend.config import DEFAULT_SYSTEM_PROMPT, TOKEN_BUDGET
from backend.providers.base import ModelProvider


@dataclass(frozen=True)
class ContextMemoryItem:
    """A memory representation queued for prompt context assembly."""

    memory_id: str
    text: str
    relevance: float = 0.0
    created_turn: int = 0


@dataclass(frozen=True)
class ContextBuildResult:
    """Assembled prompt text, provider chat messages, and exact token count."""

    assembled_prompt: str
    messages: list[dict[str, str]]
    token_count: int
    hot_ids: list[str]
    warm_ids: list[str]
    paged_in_ids: list[str]


def _coerce_items(items: Sequence[ContextMemoryItem | Mapping[str, Any]]) -> list[ContextMemoryItem]:
    coerced: list[ContextMemoryItem] = []
    for item in items:
        if isinstance(item, ContextMemoryItem):
            coerced.append(item)
        else:
            coerced.append(
                ContextMemoryItem(
                    memory_id=str(item["memory_id"]),
                    text=str(item["text"]),
                    relevance=float(item.get("relevance", 0.0)),
                    created_turn=int(item.get("created_turn", 0)),
                )
            )
    return coerced


def _order_by_relevance(items: list[ContextMemoryItem]) -> list[ContextMemoryItem]:
    return sorted(items, key=lambda it: (-it.relevance, -it.created_turn, it.memory_id))


def format_context(
    system_prompt: str,
    hot_memories: Sequence[ContextMemoryItem | Mapping[str, Any]],
    warm_memories: Sequence[ContextMemoryItem | Mapping[str, Any]],
    paged_in_memories: Sequence[ContextMemoryItem | Mapping[str, Any]],
    user_message: str,
    provider: ModelProvider,
) -> ContextBuildResult:
    """Format the prompt in exact Blueprint order without enforcing the budget assertion."""
    ordered_hot = _order_by_relevance(_coerce_items(hot_memories))
    ordered_warm = _order_by_relevance(_coerce_items(warm_memories))
    ordered_paged = _order_by_relevance(_coerce_items(paged_in_memories))

    resolved_system = system_prompt.strip() if system_prompt else DEFAULT_SYSTEM_PROMPT
    system_parts: list[str] = [f"[System Prompt]\n{resolved_system}"]

    if ordered_hot:
        hot_lines = "\n".join(f"- {item.text}" for item in ordered_hot)
        system_parts.append(f"[HOT Memories (Verbatim)]\n{hot_lines}")

    if ordered_warm:
        warm_lines = "\n".join(f"- {item.text}" for item in ordered_warm)
        system_parts.append(f"[WARM Memories (Summaries)]\n{warm_lines}")

    if ordered_paged:
        paged_lines = "\n".join(f"- {item.text}" for item in ordered_paged)
        system_parts.append(f"[Newly Paged-In Memories]\n{paged_lines}")

    system_block = "\n\n".join(system_parts)
    user_block = f"[Current User Message]\n{user_message}"
    assembled_prompt = f"{system_block}\n\n{user_block}"

    messages = [
        {"role": "system", "content": system_block},
        {"role": "user", "content": user_block},
    ]
    token_count = provider.count_tokens(assembled_prompt)

    return ContextBuildResult(
        assembled_prompt=assembled_prompt,
        messages=messages,
        token_count=token_count,
        hot_ids=[item.memory_id for item in ordered_hot],
        warm_ids=[item.memory_id for item in ordered_warm],
        paged_in_ids=[item.memory_id for item in ordered_paged],
    )


def build_context(
    system_prompt: str,
    hot_memories: Sequence[ContextMemoryItem | Mapping[str, Any]],
    warm_memories: Sequence[ContextMemoryItem | Mapping[str, Any]],
    paged_in_memories: Sequence[ContextMemoryItem | Mapping[str, Any]],
    user_message: str,
    provider: ModelProvider,
    token_budget: int = TOKEN_BUDGET,
) -> ContextBuildResult:
    """Assemble prompt in Blueprint order and assert ``count_tokens <= token_budget``."""
    result = format_context(
        system_prompt=system_prompt,
        hot_memories=hot_memories,
        warm_memories=warm_memories,
        paged_in_memories=paged_in_memories,
        user_message=user_message,
        provider=provider,
    )
    if result.token_count > token_budget:
        raise AssertionError(
            f"Assembled prompt token count ({result.token_count}) exceeds TOKEN_BUDGET ({token_budget})."
        )
    return result
