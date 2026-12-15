"""Datetime serialization helpers.

Database columns are ``timestamp without time zone`` while the app writes
everything in UTC, so naive datetimes loaded from the database are UTC wall
clock.  Serializing them with plain ``.isoformat()`` produces offset-less
strings that browsers then parse as *local* time, shifting every displayed
timestamp by the user's UTC offset.  Use :func:`isoformat_utc` so API responses
carry an explicit offset.
"""

from datetime import UTC, datetime


def isoformat_utc(value: datetime | None) -> str | None:
    """Serialize ``value`` as ISO 8601 with an explicit offset, or return None.

    Naive datetimes are treated as UTC (what the app stores); aware datetimes
    are serialized unchanged.
    """
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return value.isoformat()
