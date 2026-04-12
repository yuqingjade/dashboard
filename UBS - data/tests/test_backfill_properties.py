"""Property-based tests for backfill gap logging.

# Feature: market-data-intelligence, Property 4: Backfill gap logging
# Validates: Requirements 2.3
"""

from __future__ import annotations

import logging
from datetime import date, timedelta
from unittest.mock import MagicMock

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from sqlalchemy import create_engine

from collector.backfill_collector import BackfillCollector
from normaliser.normaliser import Normaliser
from store.database import Base
from store.raw_payload_store import RawPayloadStore
from store.store import Store

# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------

# Ticker names: 1–16 uppercase letters/digits optionally followed by .HK or .SH
ticker_strategy = st.text(
    alphabet=st.characters(whitelist_categories=("Lu", "Nd")),
    min_size=1,
    max_size=10,
).map(lambda s: s if s else "AAAA")

# Source names: non-empty alphanumeric strings
source_strategy = st.text(
    alphabet=st.characters(whitelist_categories=("Lu", "Ll", "Nd"), whitelist_characters="_-"),
    min_size=1,
    max_size=32,
)

# Date range: a start date and a positive number of days (1–5) so the range is small
_BASE_DATE = date(2023, 1, 1)

date_range_strategy = st.builds(
    lambda offset, span: (
        _BASE_DATE + timedelta(days=offset),
        _BASE_DATE + timedelta(days=offset + span - 1),
    ),
    offset=st.integers(min_value=0, max_value=300),
    span=st.integers(min_value=1, max_value=5),
)

# Empty-data responses that the source API can return
empty_response_strategy = st.sampled_from([{}, []])


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_engine():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    return engine


def _make_backfill_collector(client, engine, source: str) -> BackfillCollector:
    return BackfillCollector(
        client=client,
        raw_store=MagicMock(spec=RawPayloadStore),
        normaliser=Normaliser(),
        store=Store(engine),
        source=source,
        exchange="HKEX",
        base_url="https://api.example.com",
        engine=engine,
    )


class _CapturingHandler(logging.Handler):
    """Collects LogRecord objects emitted during a test."""

    def __init__(self):
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


# ---------------------------------------------------------------------------
# Property 4: Backfill gap logging
# ---------------------------------------------------------------------------

@given(
    ticker=ticker_strategy,
    date_range=date_range_strategy,
    source=source_strategy,
    empty_response=empty_response_strategy,
)
@settings(max_examples=100)
def test_property4_gap_log_emitted_for_every_empty_date(
    ticker, date_range, source, empty_response
):
    """Property 4: For any backfill request for a (ticker, date_range, source)
    combination where the source returns no data, the Collector SHALL emit a
    log entry containing the ticker identifier, the date range, and the source
    name.

    # Feature: market-data-intelligence, Property 4: Backfill gap logging
    # Validates: Requirements 2.3
    """
    from_date, to_date = date_range

    client = MagicMock()
    # Every API call returns empty data — simulates a complete gap for the range
    client.fetch.return_value = empty_response

    engine = _make_engine()
    collector = _make_backfill_collector(client, engine, source)

    handler = _CapturingHandler()
    collector_logger = logging.getLogger("collector")
    collector_logger.addHandler(handler)
    collector_logger.setLevel(logging.WARNING)

    try:
        result = collector.run(ticker=ticker, from_date=from_date, to_date=to_date)
    finally:
        collector_logger.removeHandler(handler)

    # No records should have been written (source returned no data)
    assert result.records_fetched == 0, (
        f"Expected 0 records fetched when source returns empty data, "
        f"got {result.records_fetched}"
    )

    # Collect all gap-related log messages
    gap_logs = [r for r in handler.records if "GAP" in r.getMessage()]

    # Number of days in the range
    num_days = (to_date - from_date).days + 1

    # There must be exactly one gap log entry per day in the range
    assert len(gap_logs) == num_days, (
        f"Expected {num_days} GAP log entries (one per day), got {len(gap_logs)}. "
        f"Messages: {[r.getMessage() for r in handler.records]}"
    )

    # Each gap log entry must contain the ticker, a date within the range, and the source
    for record in gap_logs:
        msg = record.getMessage()
        assert ticker in msg, (
            f"GAP log entry missing ticker '{ticker}': {msg}"
        )
        assert source in msg, (
            f"GAP log entry missing source name '{source}': {msg}"
        )


@given(
    ticker=ticker_strategy,
    date_range=date_range_strategy,
    source=source_strategy,
    empty_response=empty_response_strategy,
)
@settings(max_examples=100)
def test_property4_gap_log_contains_date_range_info(
    ticker, date_range, source, empty_response
):
    """Property 4 (date range): Each gap log entry SHALL reference a date
    within the requested date range, confirming the date range is captured.

    # Feature: market-data-intelligence, Property 4: Backfill gap logging
    # Validates: Requirements 2.3
    """
    from_date, to_date = date_range

    client = MagicMock()
    client.fetch.return_value = empty_response

    engine = _make_engine()
    collector = _make_backfill_collector(client, engine, source)

    handler = _CapturingHandler()
    collector_logger = logging.getLogger("collector")
    collector_logger.addHandler(handler)
    collector_logger.setLevel(logging.WARNING)

    try:
        collector.run(ticker=ticker, from_date=from_date, to_date=to_date)
    finally:
        collector_logger.removeHandler(handler)

    gap_logs = [r for r in handler.records if "GAP" in r.getMessage()]

    # Build the set of ISO date strings in the range
    all_dates_in_range = set()
    current = from_date
    while current <= to_date:
        all_dates_in_range.add(current.isoformat())
        current += timedelta(days=1)

    # Each gap log must reference a date that falls within the requested range
    for record in gap_logs:
        msg = record.getMessage()
        matched = any(d in msg for d in all_dates_in_range)
        assert matched, (
            f"GAP log entry does not reference any date in range "
            f"[{from_date} .. {to_date}]: {msg}"
        )


# ---------------------------------------------------------------------------
# Property 6: Backfill job log completeness
# ---------------------------------------------------------------------------

# Feature: market-data-intelligence, Property 6: Backfill job log completeness
# Validates: Requirements 2.5


def _make_ohlcv_raw(ticker: str, date_str: str) -> dict:
    """Return a minimal valid raw OHLCV payload for the given ticker and date.

    The timestamp is derived from the date string so each day produces a
    unique (exchange, ticker, ts, bar_type) key and is not deduplicated.
    """
    from datetime import date as _date
    import calendar as _calendar
    d = _date.fromisoformat(date_str)
    # Midnight UTC in milliseconds — unique per calendar date
    ts_ms = int(_calendar.timegm(d.timetuple())) * 1000
    return {
        "ticker": ticker,
        "date": date_str,
        "open": "10.00",
        "high": "11.00",
        "low": "9.50",
        "close": "10.50",
        "volume": 1000,
        "bar_type": "1d",
        "exchange": "HKEX",
        "timestamp": ts_ms,
    }


@given(
    ticker=ticker_strategy,
    source=source_strategy,
    num_records=st.integers(min_value=1, max_value=5),
)
@settings(max_examples=100)
def test_property6_backfill_job_log_completeness(ticker, source, num_records):
    """Property 6: For any completed backfill job, the job log entry SHALL
    contain the job completion timestamp, the target equity ticker, and the
    total number of records written.

    # Feature: market-data-intelligence, Property 6: Backfill job log completeness
    # Validates: Requirements 2.5
    """
    from_date = _BASE_DATE
    to_date = _BASE_DATE + timedelta(days=num_records - 1)

    # Build a client that returns valid OHLCV data for every date in the range
    client = MagicMock()

    def _fetch(url, params=None):
        d = (params or {}).get("date", from_date.isoformat())
        return _make_ohlcv_raw(ticker, d)

    client.fetch.side_effect = _fetch

    engine = _make_engine()
    collector = _make_backfill_collector(client, engine, source)

    result = collector.run(ticker=ticker, from_date=from_date, to_date=to_date)

    # --- Verify the CollectorResult carries the required fields ---
    assert result.completed_at is not None, (
        "CollectorResult.completed_at must be non-null after job completion"
    )
    assert result.records_fetched == num_records, (
        f"Expected records_fetched={num_records}, got {result.records_fetched}"
    )

    # --- Verify the backfill_jobs table row carries the required fields ---
    import uuid as _uuid
    from sqlalchemy.orm import Session as _Session
    from store.db_models import BackfillJobRow as _BackfillJobRow

    job_uuid = _uuid.UUID(result.job_id)
    with _Session(engine) as session:
        row = session.get(_BackfillJobRow, job_uuid)

    assert row is not None, (
        f"No backfill_jobs row found for job_id={result.job_id}"
    )
    assert row.status == "completed", (
        f"Expected status='completed', got '{row.status}'"
    )
    assert row.completed_at is not None, (
        "backfill_jobs.completed_at must be non-null after job completion"
    )
    assert row.ticker == ticker, (
        f"backfill_jobs.ticker mismatch: expected '{ticker}', got '{row.ticker}'"
    )
    assert row.records_written == num_records, (
        f"backfill_jobs.records_written mismatch: expected {num_records}, "
        f"got {row.records_written}"
    )
