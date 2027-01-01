"""Regression tests for database engine configuration."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from sqlalchemy import text
from sqlmodel import Session

from app import database


@pytest.mark.parametrize("scheme", ["sqlite:///", "sqlite+pysqlite:///"])
def test_sqlite_engine_allows_cross_thread_session_usage(tmp_path, monkeypatch, scheme):
    """A SQLite Session created in one thread must be usable in another threadpool worker."""
    db_file = tmp_path / "cross_thread.db"
    monkeypatch.setattr(database, "get_settings", lambda: SimpleNamespace(database_url=f"{scheme}{db_file}"))

    engine = database._build_engine()
    try:
        with Session(engine) as session:
            assert session.exec(text("SELECT 1")).scalar() == 1
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(lambda: session.exec(text("SELECT 2")).scalar())
                assert future.result() == 2
    finally:
        engine.dispose()


def test_non_sqlite_engine_sets_pool_options_without_sqlite_connect_args(monkeypatch):
    """Non-SQLite URLs receive explicit pool settings and no SQLite check_same_thread."""
    captured: dict = {}

    def fake_create_engine(url, **kwargs):
        captured["url"] = url
        captured["kwargs"] = kwargs
        return "fake-engine"

    monkeypatch.setattr(
        database,
        "get_settings",
        lambda: SimpleNamespace(database_url="postgresql://user:pass@localhost:5432/tensormap"),
    )
    monkeypatch.setattr(database, "create_engine", fake_create_engine)

    assert database._build_engine() == "fake-engine"
    assert captured["kwargs"]["pool_size"] == 5
    assert captured["kwargs"]["max_overflow"] == 10
    assert captured["kwargs"]["pool_recycle"] == 1800
    assert "connect_args" not in captured["kwargs"]


def test_in_memory_sqlite_engine_allows_cross_thread_session_usage(monkeypatch):
    """In-memory SQLite (sqlite://) raises ProgrammingError across threads without check_same_thread=False."""
    monkeypatch.setattr(database, "get_settings", lambda: SimpleNamespace(database_url="sqlite://"))

    engine = database._build_engine()
    try:
        with Session(engine) as session:
            assert session.exec(text("SELECT 1")).scalar() == 1
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(lambda: session.exec(text("SELECT 2")).scalar())
                assert future.result() == 2
    finally:
        engine.dispose()


@pytest.mark.parametrize("url", ["sqlite://", "sqlite:///test.db", "sqlite+pysqlite:///test.db"])
def test_sqlite_engine_passes_explicit_check_same_thread_false(monkeypatch, url):
    """SQLite URLs explicitly pass connect_args={'check_same_thread': False} to create_engine."""
    captured: dict = {}

    def fake_create_engine(engine_url, **kwargs):
        captured["url"] = engine_url
        captured["kwargs"] = kwargs
        return "fake-engine"

    monkeypatch.setattr(database, "get_settings", lambda: SimpleNamespace(database_url=url))
    monkeypatch.setattr(database, "create_engine", fake_create_engine)

    assert database._build_engine() == "fake-engine"
    assert captured["url"] == url
    assert captured["kwargs"]["connect_args"] == {"check_same_thread": False}
