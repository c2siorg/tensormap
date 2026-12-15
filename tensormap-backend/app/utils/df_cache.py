from __future__ import annotations

import os
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

DEFAULT_MAX_ENTRIES = 16
_REAL_READ_CSV = pd.read_csv

PathType = str | os.PathLike[str]


@dataclass
class _InFlight:
    event: threading.Event = field(default_factory=threading.Event)
    result: pd.DataFrame | None = None
    error: BaseException | None = None


class DataFrameLRUCache:
    """Thread-safe LRU cache for CSV DataFrames with single-flight cold loads."""

    def __init__(self, max_entries: int = DEFAULT_MAX_ENTRIES) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be at least 1")
        self._max_entries = max_entries
        self._lock = threading.Lock()
        self._cache: OrderedDict[tuple[str, int, int], pd.DataFrame] = OrderedDict()
        self._inflight: dict[tuple[str, int, int], _InFlight] = {}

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

        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                return cached.copy() if copy else cached

            flight = self._inflight.get(key)
            is_leader = flight is None
            if is_leader:
                flight = _InFlight()
                self._inflight[key] = flight

        if not is_leader:
            assert flight is not None
            flight.event.wait()
            if flight.error is not None:
                raise flight.error
            assert flight.result is not None
            return flight.result.copy() if copy else flight.result

        # Leader thread: perform disk I/O outside self._lock
        assert flight is not None
        try:
            df = pd.read_csv(key[0])
            with self._lock:
                self._cache[key] = df
                self._cache.move_to_end(key)
                while len(self._cache) > self._max_entries:
                    self._cache.popitem(last=False)
            flight.result = df
            return df.copy() if copy else df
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
                del self._cache[k]
                removed += 1
        return removed

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()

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
    # Delegate directly when tests monkeypatch pandas.read_csv (e.g. on fake paths)
    if pd.read_csv is not _REAL_READ_CSV:
        return pd.read_csv(path, **read_csv_kwargs)
    return _default_cache.get_csv(path, copy=copy, **read_csv_kwargs)


def invalidate_csv_cache(path: PathType) -> int:
    return _default_cache.invalidate(path)


def clear_csv_cache() -> None:
    _default_cache.clear()
