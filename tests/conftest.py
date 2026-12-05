"""Shared pytest fixtures and offline deterministic MockModelProvider."""

import hashlib
import math
import re
from pathlib import Path
from typing import Optional
from uuid import uuid4

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from backend.providers.base import ModelProvider
from backend.storage.blob_store import BlobStore
from backend.storage.db import _configure_sqlite_pragmas, init_db
from backend.storage.vector_store import VectorStore

_TOPIC_AXES: list[tuple[str, tuple[str, ...]]] = [
    ("database", ("postgres", "postgresql", "database", "sql", "acid", "jsonb", "schema", "index", "migration")),
    ("auth", ("jwt", "auth", "authentication", "rs256", "token", "oauth", "rbac", "login", "session")),
    ("frontend", ("react", "frontend", "vite", "css", "component", "jsx", "ui", "tailwind", "browser")),
    ("devops", ("docker", "kubernetes", "deploy", "deployment", "ci", "cd", "nginx", "container", "terraform")),
    ("testing", ("pytest", "test", "testing", "fixture", "mock", "coverage", "assertion", "benchmark")),
    ("compliance", ("hipaa", "encryption", "aes", "audit", "compliance", "gdpr", "kms", "security")),
    ("cache", ("redis", "cache", "caching", "ttl", "memcache", "eviction")),
    ("drift", ("recipe", "pasta", "coffee", "weather", "guitar", "hiking", "vacation", "movie")),
]


class MockModelProvider(ModelProvider):
    """Deterministic offline ModelProvider for unit and integration tests."""

    def __init__(
        self,
        explicit_embeddings: Optional[dict[str, list[float]]] = None,
        explicit_summaries: Optional[dict[str, str]] = None,
    ) -> None:
        self.embedding_model_name = "mock-embedding-small"
        self.summary_model_name = "mock-summary-mini"
        self.chat_model_name = "mock-chat-mini"
        self.explicit_embeddings = dict(explicit_embeddings or {})
        self.explicit_summaries = dict(explicit_summaries or {})
        self.embedding_calls: list[str] = []
        self.summarize_calls: list[tuple[str, int]] = []
        self.generate_calls: list[list[dict[str, str]]] = []

    def get_embedding(self, text: str) -> list[float]:
        """Return explicit embedding if mapped, else a deterministic topic-axis vector."""
        self.embedding_calls.append(text)
        if text in self.explicit_embeddings:
            return list(self.explicit_embeddings[text])

        lower = text.lower()
        tokens = re.findall(r"[a-z0-9_-]+", lower)
        dim = len(_TOPIC_AXES) + 4
        vec = [0.0] * dim

        matched = False
        for axis_idx, (_, keywords) in enumerate(_TOPIC_AXES):
            hits = sum(1 for kw in keywords if re.search(rf"\b{re.escape(kw)}\b", lower))
            if hits > 0:
                vec[axis_idx] = 1.0 + 0.25 * hits
                matched = True

        # Add small deterministic hash residual in trailing dims for uniqueness
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        for j in range(4):
            residual = (digest[j] / 255.0 - 0.5) * (0.08 if matched else 1.0)
            vec[len(_TOPIC_AXES) + j] = residual

        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            vec[0] = 1.0
            return vec
        return [v / norm for v in vec]

    def summarize(self, text: str, max_tokens: int = 150) -> str:
        """Return a deterministic concise summary preserving proper nouns, numbers, and decisions."""
        self.summarize_calls.append((text, max_tokens))
        if text in self.explicit_summaries:
            return self.explicit_summaries[text]

        if max_tokens <= 0:
            return ""

        # Extract salient tokens prioritizing numbers, acronyms, proper nouns, and technical terms
        raw_words = text.replace("\n", " ").split()
        high_priority: list[str] = []
        medium_priority: list[str] = []
        seen: set[str] = set()
        for word in raw_words:
            clean = word.strip(".,;:()[]{}\"'")
            if not clean:
                continue
            key = clean.lower()
            if key in seen:
                continue
            if any(ch.isdigit() for ch in clean) or clean.isupper() or clean[0].isupper() or "-" in clean or "_" in clean:
                seen.add(key)
                high_priority.append(clean)
            elif len(clean) >= 7:
                seen.add(key)
                medium_priority.append(clean)

        salient = high_priority + medium_priority
        if not salient:
            salient = raw_words

        # Fit cleanly within max_tokens using tiktoken count_tokens
        chosen: list[str] = []
        for token_word in salient:
            candidate = " ".join(chosen + [token_word])
            if self.count_tokens(candidate) <= max_tokens:
                chosen.append(token_word)
            else:
                break

        if not chosen:
            # Fallback: shrink first word/char slice if max_tokens is ultra small
            first = salient[0]
            while first and self.count_tokens(first) > max_tokens:
                first = first[:-1]
            return first or "summary"

        return " ".join(chosen)

    def generate(
        self,
        messages: list[dict[str, str]],
        max_tokens: Optional[int] = None,
        temperature: float = 0.7,
    ) -> str:
        """Produce a deterministic assistant reply echoing relevant facts present in context."""
        self.generate_calls.append(messages)
        system_content = messages[0]["content"] if messages else ""
        user_content = messages[-1]["content"] if messages else ""
        user_lower = user_content.lower()

        known_markers = [
            "PostgreSQL",
            "JSONB",
            "ACID",
            "JWT",
            "RS256",
            "React",
            "Vite",
            "HIPAA",
            "AES-256",
            "Redis",
            "Docker",
        ]
        paged_section = ""
        if "[Newly Paged-In Memories]" in system_content:
            paged_section = system_content.split("[Newly Paged-In Memories]", 1)[1]

        found = [
            m
            for m in known_markers
            if m.lower() in system_content.lower()
            and (m.lower() in user_lower or m.lower() in paged_section.lower())
        ]
        last_line = user_content.splitlines()[-1][:70] if user_content else ""
        if found:
            return f"Based on memory ({', '.join(found)}): acknowledged '{last_line}'."
        return f"Acknowledged: {last_line}"


@pytest.fixture
def mock_provider() -> MockModelProvider:
    """Provide a fresh MockModelProvider per test."""
    return MockModelProvider()


@pytest.fixture
def db_session(tmp_path: Path):
    """Provide an isolated SQLite SQLAlchemy Session for each test."""
    db_path = tmp_path / "memos_test.db"
    engine = create_engine(
        f"sqlite:///{db_path.as_posix()}",
        connect_args={"check_same_thread": False, "timeout": 30},
        poolclass=StaticPool,
        future=True,
    )
    event.listen(engine, "connect", _configure_sqlite_pragmas)
    init_db(engine)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)
    session: Session = TestingSessionLocal()
    try:
        yield session
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
        engine.dispose()


@pytest.fixture
def blob_store(tmp_path: Path) -> BlobStore:
    """Provide an isolated BlobStore directory per test."""
    return BlobStore(base_dir=tmp_path / "blobs")


@pytest.fixture
def vector_store(tmp_path: Path):
    """Provide an isolated VectorStore directory & collection per test."""
    store = VectorStore(
        persist_directory=tmp_path / "chroma",
        collection_name=f"test_memories_{uuid4().hex[:8]}",
    )
    try:
        yield store
    finally:
        del store
