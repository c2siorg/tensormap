"""Regression tests for UTC offset serialization (issue: naive ISO strings
are parsed as local time by browsers, shifting displayed timestamps)."""

from datetime import UTC, datetime

from app.shared.datetimes import isoformat_utc


def test_naive_datetime_gets_utc_offset():
    assert isoformat_utc(datetime(2026, 12, 15, 9, 13, 19)) == "2026-12-15T09:13:19+00:00"


def test_aware_datetime_kept_as_is():
    aware = datetime(2026, 12, 15, 9, 13, 19, tzinfo=UTC)
    assert isoformat_utc(aware) == "2026-12-15T09:13:19+00:00"


def test_none_passes_through():
    assert isoformat_utc(None) is None
