"""Tests for shared CSV header extraction helper."""

from app.shared.csv_columns import read_csv_columns


def test_read_csv_columns_returns_header_list(tmp_path):
    csv_file = tmp_path / "sample.csv"
    csv_file.write_text("a,b,c\n1,2,3\n", encoding="utf-8")
    assert read_csv_columns(str(csv_file)) == ["a", "b", "c"]


def test_read_csv_columns_empty_file_returns_none(tmp_path):
    empty_file = tmp_path / "empty.csv"
    empty_file.write_text("", encoding="utf-8")
    assert read_csv_columns(str(empty_file)) is None


def test_read_csv_columns_missing_file_returns_none(tmp_path):
    assert read_csv_columns(str(tmp_path / "missing.csv")) is None
