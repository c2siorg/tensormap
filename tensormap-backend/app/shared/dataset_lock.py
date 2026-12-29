"""Dataset-scoped synchronization for operations that mutate dataset files."""

import threading
import uuid
from collections.abc import Iterator
from contextlib import contextmanager

_DATASET_LOCKS_GUARD = threading.Lock()
_DATASET_LOCKS: dict[str, tuple[threading.Lock, int]] = {}


@contextmanager
def dataset_operation_lock(file_id: uuid.UUID) -> Iterator[None]:
    """Serialize in-process mutations of one dataset without retaining idle locks."""
    key = str(file_id)
    with _DATASET_LOCKS_GUARD:
        lock_entry = _DATASET_LOCKS.get(key)
        lock, users = lock_entry if lock_entry is not None else (threading.Lock(), 0)
        _DATASET_LOCKS[key] = (lock, users + 1)

    try:
        with lock:
            yield
    finally:
        with _DATASET_LOCKS_GUARD:
            lock, users = _DATASET_LOCKS[key]
            if users == 1:
                del _DATASET_LOCKS[key]
            else:
                _DATASET_LOCKS[key] = (lock, users - 1)
