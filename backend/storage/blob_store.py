"""Local JSON blob storage for verbatim memory texts and summaries."""

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from backend.config import settings
from backend.models.schemas import BlobPayloadSchema

_SAFE_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")


class BlobStore:
    """Persists raw memory payloads as ``storage/blobs/{memory_id}.json``."""

    def __init__(self, base_dir: Path | str | None = None) -> None:
        self.base_dir = Path(base_dir or settings.blobs_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def compute_memory_id(raw_text: str) -> str:
        """Compute deterministic SHA-256 content-addressed ID for raw text."""
        return hashlib.sha256(raw_text.encode("utf-8")).hexdigest()

    def _blob_path(self, memory_id: str) -> Path:
        if not memory_id or not _SAFE_ID_PATTERN.match(memory_id):
            raise ValueError(f"Invalid memory_id for blob storage: {memory_id!r}")
        return self.base_dir / f"{memory_id}.json"

    def save(
        self,
        memory_id: str,
        raw_text: str,
        embedding_model: str,
        summary: Optional[str] = None,
        created_at: Optional[str] = None,
    ) -> Path:
        """Write a memory payload to ``{memory_id}.json`` atomically."""
        target = self._blob_path(memory_id)
        payload = BlobPayloadSchema(
            raw_text=raw_text,
            summary=summary,
            embedding_model=embedding_model,
            created_at=created_at or datetime.now(timezone.utc).isoformat(),
        )

        tmp_path = target.with_suffix(".json.tmp")
        with tmp_path.open("w", encoding="utf-8") as f:
            json.dump(payload.model_dump(), f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, target)
        return target

    def load(self, memory_id: str) -> dict[str, Optional[str]]:
        """Load and validate a memory payload from ``{memory_id}.json``."""
        target = self._blob_path(memory_id)
        if not target.exists():
            raise FileNotFoundError(f"Blob not found for memory_id={memory_id!r} at {target}")
        with target.open("r", encoding="utf-8") as f:
            data = json.load(f)
        validated = BlobPayloadSchema.model_validate(data)
        return validated.model_dump()

    def update_summary(self, memory_id: str, summary: str) -> dict[str, Optional[str]]:
        """Attach a summary to an existing blob without overwriting an existing one."""
        existing = self.load(memory_id)
        if existing.get("summary") is not None:
            # Never overwrite or re-summarize an existing summary (prevents cascading compression).
            return existing
        self.save(
            memory_id=memory_id,
            raw_text=existing["raw_text"],
            embedding_model=existing["embedding_model"],
            summary=summary,
            created_at=existing["created_at"],
        )
        return self.load(memory_id)

    def exists(self, memory_id: str) -> bool:
        """Check whether a blob file exists for ``memory_id``."""
        return self._blob_path(memory_id).exists()

    def delete(self, memory_id: str) -> bool:
        """Delete the blob file for ``memory_id`` if present."""
        target = self._blob_path(memory_id)
        if target.exists():
            target.unlink()
            return True
        return False
