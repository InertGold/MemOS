"""Unit tests for the non-cascading Compressor (backend/core/compressor.py)."""

from backend.config import COMPRESSION_RATIO_TARGET
from backend.core.compressor import Compressor
from backend.storage.blob_store import BlobStore
from tests.conftest import MockModelProvider


def test_single_pass_compression_preserves_raw_text_and_facts(
    mock_provider: MockModelProvider,
    blob_store: BlobStore,
) -> None:
    raw_text = (
        "Architecture Decision Turn 1: We selected PostgreSQL 16 as our primary database "
        "with port 5432 and JSONB indexing because we require strict ACID compliance, "
        "multi-table foreign keys, and deterministic transactional migrations across services."
    )
    mem_id = BlobStore.compute_memory_id(raw_text)
    blob_store.save(
        memory_id=mem_id,
        raw_text=raw_text,
        embedding_model=mock_provider.embedding_model_name,
    )

    compressor = Compressor(
        provider=mock_provider,
        blob_store=blob_store,
        compression_ratio_target=COMPRESSION_RATIO_TARGET,
    )
    result = compressor.compress_with_stats(mem_id)

    assert not result.already_summarized
    assert result.raw_tokens == mock_provider.count_tokens(raw_text)
    assert result.target_tokens <= int(result.raw_tokens * 0.30)
    assert result.summary_tokens <= result.target_tokens
    assert "PostgreSQL" in result.summary
    assert "16" in result.summary
    assert "5432" in result.summary or "ACID" in result.summary

    # Verify BlobStore kept raw_text intact and stored summary
    loaded = blob_store.load(mem_id)
    assert loaded["raw_text"] == raw_text
    assert loaded["summary"] == result.summary
    assert len(mock_provider.summarize_calls) == 1
    assert mock_provider.summarize_calls[0][1] == result.target_tokens


def test_non_cascading_never_resummarizes_existing_summary(
    mock_provider: MockModelProvider,
    blob_store: BlobStore,
) -> None:
    raw_text = (
        "Auth Decision Turn 3: All API endpoints authenticate with JWT RS256 signed tokens "
        "expiring every 900 seconds and rotated via JWKS endpoint."
    )
    mem_id = BlobStore.compute_memory_id(raw_text)
    blob_store.save(
        memory_id=mem_id,
        raw_text=raw_text,
        embedding_model=mock_provider.embedding_model_name,
    )

    compressor = Compressor(provider=mock_provider, blob_store=blob_store)
    first_summary = compressor.compress(mem_id)
    assert len(mock_provider.summarize_calls) == 1

    # Second compression call must return cached summary with zero extra LLM calls
    second_result = compressor.compress_with_stats(mem_id)
    assert second_result.already_summarized is True
    assert second_result.summary == first_summary
    assert len(mock_provider.summarize_calls) == 1

    # Blob raw_text and summary remain unchanged
    loaded = blob_store.load(mem_id)
    assert loaded["raw_text"] == raw_text
    assert loaded["summary"] == first_summary
