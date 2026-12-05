"""ChromaDB wrapper for MemOS memory embeddings."""

from pathlib import Path
from typing import Any, Optional

import chromadb
from chromadb.api import ClientAPI
from chromadb.api.models.Collection import Collection

from backend.config import settings
from backend.models.schemas import MemoryTier, VectorSearchResult


class VectorStore:
    """Manages the local ChromaDB ``memory_embeddings`` collection."""

    def __init__(
        self,
        persist_directory: Path | str | None = None,
        collection_name: str | None = None,
        client: ClientAPI | None = None,
    ) -> None:
        self.persist_directory = Path(persist_directory or settings.chroma_dir)
        self.collection_name = collection_name or settings.chroma_collection_name

        if client is not None:
            self.client = client
        else:
            self.persist_directory.mkdir(parents=True, exist_ok=True)
            self.client = chromadb.PersistentClient(path=str(self.persist_directory))

        self.collection: Collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert_memory(
        self,
        memory_id: str,
        embedding: list[float],
        tier: MemoryTier | str,
        created_turn: int,
        raw_text: Optional[str] = None,
    ) -> None:
        """Insert or update a memory vector and its metadata payload."""
        tier_value = tier.value if isinstance(tier, MemoryTier) else str(tier)
        metadata: dict[str, Any] = {
            "memory_id": memory_id,
            "tier": tier_value,
            "created_turn": int(created_turn),
        }
        kwargs: dict[str, Any] = {
            "ids": [memory_id],
            "embeddings": [embedding],
            "metadatas": [metadata],
        }
        if raw_text is not None:
            kwargs["documents"] = [raw_text]
        self.collection.upsert(**kwargs)

    def query_similar(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        exclude_ids: Optional[list[str]] = None,
        where: Optional[dict[str, Any]] = None,
    ) -> list[VectorSearchResult]:
        """Return up to ``top_k`` memories most similar to ``query_embedding``."""
        total = self.collection.count()
        if total == 0 or top_k <= 0:
            return []

        excluded = set(exclude_ids or [])
        fetch_k = min(total, top_k + len(excluded))

        query_kwargs: dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": fetch_k,
            "include": ["metadatas", "distances"],
        }
        if where:
            query_kwargs["where"] = where

        raw = self.collection.query(**query_kwargs)
        ids_batch = raw.get("ids") or [[]]
        distances_batch = raw.get("distances") or [[]]
        metadatas_batch = raw.get("metadatas") or [[]]

        results: list[VectorSearchResult] = []
        for mem_id, dist, meta in zip(ids_batch[0], distances_batch[0], metadatas_batch[0]):
            if mem_id in excluded:
                continue
            distance = float(dist)
            # Cosine distance in ChromaDB is (1 - cosine_similarity).
            similarity = max(-1.0, min(1.0, 1.0 - distance))
            results.append(
                VectorSearchResult(
                    memory_id=mem_id,
                    distance=distance,
                    similarity=similarity,
                    metadata=dict(meta or {}),
                )
            )
            if len(results) >= top_k:
                break

        return results

    def update_tier(self, memory_id: str, tier: MemoryTier | str) -> None:
        """Update the ``tier`` metadata field for an existing memory."""
        existing = self.get_memory(memory_id)
        if existing is None:
            raise KeyError(f"Memory '{memory_id}' not found in collection '{self.collection_name}'")
        tier_value = tier.value if isinstance(tier, MemoryTier) else str(tier)
        metadata = dict(existing.get("metadata") or {})
        metadata["tier"] = tier_value
        self.collection.update(ids=[memory_id], metadatas=[metadata])

    def get_memory(self, memory_id: str) -> Optional[dict[str, Any]]:
        """Fetch a single memory's stored metadata, document, and embedding."""
        res = self.collection.get(
            ids=[memory_id],
            include=["metadatas", "documents", "embeddings"],
        )
        ids = res.get("ids") or []
        if not ids:
            return None
        embeddings = res.get("embeddings")
        documents = res.get("documents")
        metadatas = res.get("metadatas")
        return {
            "memory_id": ids[0],
            "metadata": metadatas[0] if metadatas else {},
            "document": documents[0] if documents else None,
            "embedding": list(embeddings[0]) if embeddings is not None and len(embeddings) > 0 else None,
        }

    def delete_memory(self, memory_id: str) -> None:
        """Delete a memory entry by ID."""
        self.collection.delete(ids=[memory_id])

    def count(self) -> int:
        """Return total number of embeddings in the collection."""
        return self.collection.count()
