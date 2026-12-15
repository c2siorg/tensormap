import threading
import time
import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from app.schemas.data_process import TransformationItem
from app.services.data_process import preprocess_data, revert_data_process_service
from app.services.data_upload import delete_one_file_by_id_service
from app.utils.df_cache import (
    DataFrameLRUCache,
    clear_csv_cache,
    invalidate_csv_cache,
    read_csv_cached,
)


def _write_csv(path: Path, rows: int = 10) -> Path:
    df = pd.DataFrame({"a": range(rows), "b": [x * 2 for x in range(rows)]})
    df.to_csv(path, index=False)
    return path


def test_cache_hit_avoids_second_read(tmp_path: Path) -> None:
    csv_path = _write_csv(tmp_path / "data.csv")
    cache = DataFrameLRUCache(max_entries=4)

    with patch("app.utils.df_cache.pd.read_csv", wraps=pd.read_csv) as spy:
        df1 = cache.get_csv(csv_path)
        df2 = cache.get_csv(str(csv_path))

    assert spy.call_count == 1
    pd.testing.assert_frame_equal(df1, df2)


def test_single_flight_deduplicates_concurrent_cold_loads(tmp_path: Path) -> None:
    csv_path = _write_csv(tmp_path / "concurrent.csv")
    cache = DataFrameLRUCache(max_entries=4)
    real_read_csv = pd.read_csv
    call_count = 0
    count_lock = threading.Lock()

    def slow_read_csv(*args, **kwargs):
        nonlocal call_count
        with count_lock:
            call_count += 1
        time.sleep(0.05)  # Keep cold load open so all 7 threads collide
        return real_read_csv(*args, **kwargs)

    barrier = threading.Barrier(7)
    results: list[pd.DataFrame] = []
    errors: list[BaseException] = []

    def worker() -> None:
        try:
            barrier.wait()
            results.append(cache.get_csv(str(csv_path)))
        except BaseException as exc:
            errors.append(exc)

    with patch("app.utils.df_cache.pd.read_csv", side_effect=slow_read_csv):
        threads = [threading.Thread(target=worker) for _ in range(7)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    assert not errors
    assert len(results) == 7
    assert call_count == 1


def test_mutation_isolation(tmp_path: Path) -> None:
    csv_path = _write_csv(tmp_path / "mutate.csv")
    cache = DataFrameLRUCache(max_entries=4)

    df1 = cache.get_csv(str(csv_path))
    df1["a"] = 999

    df2 = cache.get_csv(str(csv_path))
    assert df2["a"].iloc[0] == 0


def test_auto_invalidation_on_file_change(tmp_path: Path) -> None:
    csv_path = _write_csv(tmp_path / "changing.csv", rows=5)
    cache = DataFrameLRUCache(max_entries=4)

    df1 = cache.get_csv(str(csv_path))
    assert len(df1) == 5

    _write_csv(csv_path, rows=12)
    df2 = cache.get_csv(str(csv_path))
    assert len(df2) == 12


def test_lru_eviction(tmp_path: Path) -> None:
    p1 = _write_csv(tmp_path / "1.csv")
    p2 = _write_csv(tmp_path / "2.csv")
    p3 = _write_csv(tmp_path / "3.csv")
    cache = DataFrameLRUCache(max_entries=2)

    cache.get_csv(str(p1))
    cache.get_csv(str(p2))
    cache.get_csv(str(p1))  # Touch p1 so p2 becomes LRU
    cache.get_csv(str(p3))  # Evicts p2

    assert len(cache) == 2
    assert cache.invalidate(str(p2)) == 0
    assert cache.invalidate(str(p1)) == 1


def test_explicit_invalidate_and_error_propagation(tmp_path: Path) -> None:
    csv_path = _write_csv(tmp_path / "err.csv")
    cache = DataFrameLRUCache(max_entries=4)

    cache.get_csv(str(csv_path))
    assert cache.invalidate(str(csv_path)) == 1

    with (
        patch("app.utils.df_cache.pd.read_csv", side_effect=ValueError("bad csv")),
        pytest.raises(ValueError, match="bad csv"),
    ):
        cache.get_csv(str(csv_path))


def test_service_mutations_invalidate_default_cache(tmp_path: Path) -> None:
    clear_csv_cache()
    file_id = uuid.uuid4()
    csv_path = _write_csv(tmp_path / "service_data.csv", rows=6)

    file_record = MagicMock()
    file_record.id = file_id
    file_record.file_name = "service_data"
    file_record.disk_name = "service_data.csv"
    file_record.file_type = "csv"
    file_record.columns = ["a", "b"]

    db = MagicMock()
    db.exec.return_value.first.side_effect = [
        file_record,  # preprocess_data DataFile lookup
        None,  # preprocess_data DataProcess target check
        file_record,  # revert_data_process_service DataFile lookup
        None,  # revert_data_process_service DataProcess target sync
        file_record,  # delete_one_file_by_id_service DataFile lookup
    ]
    db.exec.return_value.all.return_value = []

    read_csv_cached(csv_path)

    with patch("app.services.data_process.get_settings") as mock_settings:
        mock_settings.return_value.upload_folder = str(tmp_path)

        # 1. preprocess_data overwrites CSV and invalidates pre-transform cache entry
        _, status = preprocess_data(
            db,
            file_id,
            [TransformationItem(transformation="Drop Column", feature="b")],
        )
        assert status == 200
        df_after_preprocess = read_csv_cached(csv_path)
        assert list(df_after_preprocess.columns) == ["a"]

        # 2. revert_data_process_service restores .bak and invalidates post-transform entry
        _, status = revert_data_process_service(db, file_id)
        assert status == 200
        df_after_revert = read_csv_cached(csv_path)
        assert list(df_after_revert.columns) == ["a", "b"]

    # 3. delete_one_file_by_id_service evicts cached entry upon deletion
    with patch("app.services.data_upload.get_settings") as mock_upload_settings:
        mock_upload_settings.return_value.upload_folder = str(tmp_path)
        _, status = delete_one_file_by_id_service(db, file_id)
        assert status == 200

    assert invalidate_csv_cache(csv_path) == 0
