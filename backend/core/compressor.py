"""Non-cascading single-pass LLM compressor for WARM tier memories."""

from dataclasses import dataclass
from typing import Any

from backend.config import COMPRESSION_RATIO_TARGET
from backend.providers.base import ModelProvider
from backend.storage.blob_store import BlobStore


@dataclass(frozen=True)
class CompressionResult:
    """Outcome of compressing (or retrieving cached summary for) a memory."""

    memory_id: str
    summary: str
    raw_tokens: int
    summary_tokens: int
    target_tokens: int
    already_summarized: bool


class Compressor:
    """Single-pass compressor that targets <= 30% token ratio without cascading."""

    def __init__(
        self,
        provider: ModelProvider,
        blob_store: BlobStore,
        compression_ratio_target: float = COMPRESSION_RATIO_TARGET,
    ) -> None:
        if not (0.0 < compression_ratio_target <= 1.0):
            raise ValueError(
                f"compression_ratio_target must be in (0.0, 1.0], got {compression_ratio_target}"
            )
        self.provider = provider
        self.blob_store = blob_store
        self.compression_ratio_target = float(compression_ratio_target)

    @staticmethod
    def _resolve_memory_id(memory_or_id: str | Any) -> str:
        if isinstance(memory_or_id, str):
            return memory_or_id
        return str(memory_or_id.memory_id)

    def compress_with_stats(self, memory_or_id: str | Any) -> CompressionResult:
        """Compress a memory once via ``ModelProvider.summarize()``, never re-summarizing."""
        memory_id = self._resolve_memory_id(memory_or_id)
        blob = self.blob_store.load(memory_id)
        raw_text = blob["raw_text"] or ""
        raw_tokens = self.provider.count_tokens(raw_text)
        target_tokens = max(1, int(raw_tokens * self.compression_ratio_target)) if raw_tokens > 0 else 0

        existing_summary = blob.get("summary")
        if existing_summary is not None:
            # Never re-summarize an existing summary (prevents cascading compression).
            summary_tokens = self.provider.count_tokens(existing_summary)
            return CompressionResult(
                memory_id=memory_id,
                summary=existing_summary,
                raw_tokens=raw_tokens,
                summary_tokens=summary_tokens,
                target_tokens=target_tokens,
                already_summarized=True,
            )

        if raw_tokens == 0:
            summary = ""
            self.blob_store.update_summary(memory_id, summary)
            return CompressionResult(
                memory_id=memory_id,
                summary=summary,
                raw_tokens=0,
                summary_tokens=0,
                target_tokens=0,
                already_summarized=False,
            )

        generated = self.provider.summarize(raw_text, max_tokens=target_tokens).strip()
        if not generated:
            raise ValueError(f"ModelProvider.summarize returned an empty summary for {memory_id!r}")

        # Persist summary without deleting or modifying raw_text.
        updated_blob = self.blob_store.update_summary(memory_id, generated)
        saved_summary = updated_blob["summary"] or generated
        summary_tokens = self.provider.count_tokens(saved_summary)

        return CompressionResult(
            memory_id=memory_id,
            summary=saved_summary,
            raw_tokens=raw_tokens,
            summary_tokens=summary_tokens,
            target_tokens=target_tokens,
            already_summarized=False,
        )

    def compress(self, memory_or_id: str | Any) -> str:
        """Return a single-pass summary for ``memory_or_id``, preserving ``raw_text``."""
        return self.compress_with_stats(memory_or_id).summary
