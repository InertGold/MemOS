"""SQLAlchemy engine configuration, table initialization, and session helpers."""

from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from backend.config import settings
from backend.models.orm import Base, BranchState, DecisionLog, Memory, Version


def _configure_sqlite_pragmas(dbapi_connection, _connection_record) -> None:
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON;")
    cursor.execute("PRAGMA busy_timeout=5000;")
    cursor.close()


def create_db_engine(
    database_url: str | None = None,
    *,
    use_static_pool: bool = False,
) -> Engine:
    """Create a SQLAlchemy engine, ensuring the SQLite parent directory exists."""
    url = database_url or settings.resolved_database_url()
    connect_args: dict[str, object] = {}
    engine_kwargs: dict[str, object] = {"future": True}

    if url.startswith("sqlite"):
        connect_args["check_same_thread"] = False
        connect_args["timeout"] = 30
        if url == "sqlite:///:memory:" or use_static_pool:
            engine_kwargs["poolclass"] = StaticPool
        if url != "sqlite:///:memory:" and url.startswith("sqlite:///"):
            db_path = Path(url.removeprefix("sqlite:///"))
            db_path.parent.mkdir(parents=True, exist_ok=True)

    db_engine = create_engine(url, connect_args=connect_args, **engine_kwargs)
    if url.startswith("sqlite"):
        event.listen(db_engine, "connect", _configure_sqlite_pragmas)
    return db_engine


engine: Engine = create_db_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)


def init_db(db_engine: Engine | None = None) -> None:
    """Create all database tables if they do not already exist."""
    target_engine = db_engine or engine
    Base.metadata.create_all(bind=target_engine)


def get_db() -> Generator[Session, None, None]:
    """Yield a SQLAlchemy session for FastAPI dependency injection."""
    db = SessionLocal()
    try:
        yield db
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


@contextmanager
def get_session(session_factory: sessionmaker[Session] | None = None) -> Generator[Session, None, None]:
    """Context manager for standalone scripts and engine modules."""
    factory = session_factory or SessionLocal
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


__all__ = [
    "Base",
    "BranchState",
    "DecisionLog",
    "Memory",
    "SessionLocal",
    "Version",
    "create_db_engine",
    "engine",
    "get_db",
    "get_session",
    "init_db",
]
