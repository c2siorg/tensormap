from __future__ import annotations

import os
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

DEFAULT_MAX_ENTRIES = 16
MAX_CACHE_BYTES = 256 * 1024 * 1024

PathType = str | os.PathLike[str]


@dataclass(frozen=True)
class _CacheEntry:
    df: pd.DataFrame
    size_bytes: int


@dataclass
class _InFlight:
    event: threading.Event = field(default_factory=threading.Event)
    result: pd.DataFrame | None = None
    error: BaseException | None = None


class DataFrameLRUCache:
    """Thread-safe LRU cache for CSV DataFrames with single-flight cold loads."""

    def __init__(
        self,
        max_entries: int = DEFAULT_MAX_ENTRIES,
        max_bytes: int | None = None,
    ) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be at least 1")
        if max_bytes is not None and max_bytes < 1:
            raise ValueError("max_bytes must be at least 1")
        self._max_entries = max_entries
        self._max_bytes = max_bytes
        self._lock = threading.Lock()
        self._cache: OrderedDict[tuple[str, int, int], _CacheEntry] = OrderedDict()
        self._current_bytes = 0
        self._inflight: dict[tuple[str, int, int], _InFlight] = {}

    @property
    def current_bytes(self) -> int:
        with self._lock:
            return self._current_bytes

    def _effective_max_bytes(self) -> int:
        return self._max_bytes if self._max_bytes is not None else MAX_CACHE_BYTES

    @staticmethod
    def _make_key(path: PathType) -> tuple[str, int, int]:
        abs_path = os.path.realpath(path)
        st = os.stat(abs_path)
        return (abs_path, st.st_mtime_ns, st.st_size)

    def get_csv(
        self,
        path: PathType,
        *,
        copy: bool = True,
        **read_csv_kwargs: Any,
    ) -> pd.DataFrame:
        # Bypass cache if caller passes custom read_csv options (e.g. nrows, usecols)
        if read_csv_kwargs:
            return pd.read_csv(path, **read_csv_kwargs)

        key = self._make_key(path)

        cached_entry: _CacheEntry | None = None
        flight: _InFlight | None = None
        is_leader = False

        with self._lock:
            cached_entry = self._cache.get(key)
            if cached_entry is not None:
                self._cache.move_to_end(key)
            else:
                flight = self._inflight.get(key)
                is_leader = flight is None
                if is_leader:
                    flight = _InFlight()
                    self._inflight[key] = flight

        if cached_entry is not None:
            return cached_entry.df.copy(deep=True) if copy else cached_entry.df

        if not is_leader:
            assert flight is not None
            flight.event.wait()
            if flight.error is not None:
                raise flight.error
            assert flight.result is not None
            return flight.result.copy(deep=True) if copy else flight.result

        # Leader thread: perform disk I/O and size computation outside self._lock
        assert flight is not None
        try:
            df = pd.read_csv(key[0])
            entry_bytes = int(df.memory_usage(deep=True).sum())
            max_bytes = self._effective_max_bytes()

            if entry_bytes <= max_bytes:
                with self._lock:
                    existing = self._cache.pop(key, None)
                    if existing is not None:
                        self._current_bytes -= existing.size_bytes
                    while self._cache and (
                        self._current_bytes + entry_bytes > max_bytes or len(self._cache) >= self._max_entries
                    ):
                        _, evicted = self._cache.popitem(last=False)
                        self._current_bytes -= evicted.size_bytes
                    self._cache[key] = _CacheEntry(df=df, size_bytes=entry_bytes)
                    self._current_bytes += entry_bytes

            flight.result = df
            return df.copy(deep=True) if copy else df
        except BaseException as exc:
            flight.error = exc
            raise
        finally:
            with self._lock:
                self._inflight.pop(key, None)
            flight.event.set()

    def invalidate(self, path: PathType) -> int:
        """Remove all cached entries for `path` (regardless of mtime/size)."""
        abs_path = os.path.realpath(path)
        removed = 0
        with self._lock:
            stale_keys = [k for k in self._cache if k[0] == abs_path]
            for k in stale_keys:
                evicted = self._cache.pop(k)
                self._current_bytes -= evicted.size_bytes
                removed += 1
        return removed

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()
            self._current_bytes = 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._cache)


_default_cache = DataFrameLRUCache()


def read_csv_cached(
    path: PathType,
    *,
    copy: bool = True,
    **read_csv_kwargs: Any,
) -> pd.DataFrame:
    return _default_cache.get_csv(path, copy=copy, **read_csv_kwargs)


def invalidate_csv_cache(path: PathType) -> int:
    return _default_cache.invalidate(path)


def clear_csv_cache() -> None:
    _default_cache.clear()
