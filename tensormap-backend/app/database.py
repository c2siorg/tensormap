"""Database engine and session dependency for FastAPI."""

from collections.abc import Generator
from contextlib import contextmanager

from sqlmodel import Session, create_engine

from app.config import get_settings


def _build_engine():
    """Create a SQLAlchemy engine with settings appropriate for the configured database."""
    settings = get_settings()
    url = settings.database_url
    kwargs: dict = {"pool_pre_ping": True}

    if url.startswith(("sqlite://", "sqlite+")):
        # FastAPI runs sync dependencies (get_db) in a threadpool worker while
        # async routes offload DB work via run_in_threadpool / asyncio.to_thread,
        # which can execute on a different worker thread.
        kwargs["connect_args"] = {"check_same_thread": False}
    else:
        # Apply explicit pool sizing only for non-SQLite engines;
        # SQLite typically uses different pooling semantics,
        # so we rely on SQLAlchemy's defaults for SQLite URLs.
        kwargs.update({"pool_size": 5, "max_overflow": 10, "pool_recycle": 1800})

    return create_engine(url, **kwargs)


engine = _build_engine()


def get_db() -> Generator[Session, None, None]:
    """Yield a SQLModel session and close it when the request finishes."""
    with Session(engine) as session:
        yield session


@contextmanager
def get_session() -> Generator[Session, None, None]:
    """Context manager for getting a database session outside of FastAPI requests."""
    with Session(engine) as session:
        yield session
