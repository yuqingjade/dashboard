"""Tests for the ArchivalJob."""

from __future__ import annotations

import json
import os
from datetime import date, timedelta

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from store.database import Base
from store.db_models import OHLCVRow
from dq_monitor.archival import ArchivalJob


@pytest.fixture()
def engine():
    eng = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(eng)
    yield eng
    eng.dispose()


def _ms(d: date) -> int:
    """Convert a date to Unix milliseconds."""
    from datetime import datetime
    return int(datetime(d.year, d.month, d.day).timestamp()) * 1000


def _insert_ohlcv(engine, exchange: str, ticker: str, ts: int) -> None:
    with Session(engine) as session:
        session.add(OHLCVRow(
            exchange=exchange,
            ticker=ticker,
            ts=ts,
            bar_type="1d",
            open="100.00",
            high="110.00",
            low="90.00",
            close="105.00",
            volume=1000,
        ))
        session.commit()


def test_archival_moves_old_records_to_file(engine, tmp_path):
    old_ts = _ms(date.today() - timedelta(days=400))
    new_ts = _ms(date.today() - timedelta(days=10))

    _insert_ohlcv(engine, "NYSE", "AAPL", old_ts)
    _insert_ohlcv(engine, "NYSE", "MSFT", new_ts)

    job = ArchivalJob(engine, archive_dir=str(tmp_path))
    job.run(retention_days=365)

    # Old record should be in archive file
    archive_file = tmp_path / "ohlcv_archive.jsonl"
    assert archive_file.exists()
    lines = archive_file.read_text().strip().splitlines()
    assert len(lines) == 1
    archived = json.loads(lines[0])
    assert archived["ticker"] == "AAPL"
    assert archived["ts"] == old_ts

    # Old record removed from DB, new record remains
    with Session(engine) as session:
        remaining = session.execute(select(OHLCVRow)).scalars().all()
    assert len(remaining) == 1
    assert remaining[0].ticker == "MSFT"


def test_archival_returns_count(engine, tmp_path):
    old_ts = _ms(date.today() - timedelta(days=400))
    _insert_ohlcv(engine, "NYSE", "AAPL", old_ts)
    _insert_ohlcv(engine, "NYSE", "MSFT", old_ts)

    job = ArchivalJob(engine, archive_dir=str(tmp_path))
    result = job.run(retention_days=365)

    assert result == {"archived": 2}


# ---------------------------------------------------------------------------
# Property 23: Archival instead of deletion
# Feature: market-data-intelligence, Property 23: Archival instead of deletion
# Validates: Requirements 8.5
# ---------------------------------------------------------------------------

from datetime import datetime as _dt

from hypothesis import given, settings
from hypothesis import strategies as st
from sqlalchemy import create_engine as _create_engine

# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------

_EXCHANGES = st.sampled_from(["HKEX", "SSE"])
_BAR_TYPES = st.sampled_from(["tick", "1m", "1d"])

_TICKER_POOL = [
    "1072.HK", "601012.SH", "AAPL", "MSFT", "GOOG",
    "TSLA", "AMZN", "BABA", "NVDA", "META",
]

# Retention threshold: 30..730 days
_retention_days_strategy = st.integers(min_value=30, max_value=730)

# Age offsets for "old" records: threshold+1 .. threshold+500 days older than today
# Age offsets for "new" records: 0 .. threshold-1 days older than today


@st.composite
def archival_scenario(draw):
    """Generate a mixed set of old (archivable) and new (not archivable) OHLCV records.

    Returns a dict with:
      - retention_days: int
      - old_records: list of (exchange, ticker, ts) — older than threshold
      - new_records: list of (exchange, ticker, ts) — newer than threshold
    """
    retention_days = draw(_retention_days_strategy)

    # Generate 1..5 old records (should be archived)
    n_old = draw(st.integers(min_value=1, max_value=5))
    old_records = []
    for _ in range(n_old):
        extra_days = draw(st.integers(min_value=1, max_value=500))
        age_days = retention_days + extra_days
        record_date = date.today() - timedelta(days=age_days)
        ts = int(_dt(record_date.year, record_date.month, record_date.day).timestamp()) * 1000
        exchange = draw(_EXCHANGES)
        ticker = draw(st.sampled_from(_TICKER_POOL))
        bar_type = draw(_BAR_TYPES)
        old_records.append({"exchange": exchange, "ticker": ticker, "ts": ts, "bar_type": bar_type})

    # Generate 0..5 new records (should NOT be archived)
    n_new = draw(st.integers(min_value=0, max_value=5))
    new_records = []
    for _ in range(n_new):
        # age strictly less than retention_days (0..retention_days-1)
        age_days = draw(st.integers(min_value=0, max_value=max(0, retention_days - 1)))
        record_date = date.today() - timedelta(days=age_days)
        ts = int(_dt(record_date.year, record_date.month, record_date.day).timestamp()) * 1000
        exchange = draw(_EXCHANGES)
        ticker = draw(st.sampled_from(_TICKER_POOL))
        bar_type = draw(_BAR_TYPES)
        new_records.append({"exchange": exchange, "ticker": ticker, "ts": ts, "bar_type": bar_type})

    return {
        "retention_days": retention_days,
        "old_records": old_records,
        "new_records": new_records,
    }


def _make_engine_for_archival():
    from store.database import Base as _Base
    engine = _create_engine("sqlite:///:memory:")
    _Base.metadata.create_all(engine)
    return engine


def _insert_record(engine, exchange: str, ticker: str, ts: int, bar_type: str) -> None:
    with Session(engine) as session:
        session.add(OHLCVRow(
            exchange=exchange,
            ticker=ticker,
            ts=ts,
            bar_type=bar_type,
            open="100.00",
            high="110.00",
            low="90.00",
            close="105.00",
            volume=1000,
        ))
        session.commit()


def _load_archive(archive_path: str) -> list[dict]:
    """Load all records from the JSONL cold storage file."""
    if not os.path.exists(archive_path):
        return []
    with open(archive_path) as f:
        return [json.loads(line) for line in f if line.strip()]


# ---------------------------------------------------------------------------
# Property 23a: Old records are moved to cold storage and remain retrievable
# ---------------------------------------------------------------------------

@given(scenario=archival_scenario())
@settings(max_examples=100)
def test_property23_old_records_retrievable_via_cold_storage_path(scenario):
    """Property 23: For any OHLCV record whose timestamp is older than the
    configured retention threshold, the archival process SHALL move the record
    to cold storage and the record SHALL remain retrievable via the cold
    storage path.

    # Feature: market-data-intelligence, Property 23: Archival instead of deletion
    # Validates: Requirements 8.5
    """
    import tempfile
    retention_days: int = scenario["retention_days"]
    old_records: list[dict] = scenario["old_records"]
    new_records: list[dict] = scenario["new_records"]

    engine = _make_engine_for_archival()

    # Insert all records (old + new), deduplicating by (exchange, ticker, ts, bar_type)
    seen = set()
    all_records = old_records + new_records
    for rec in all_records:
        key = (rec["exchange"], rec["ticker"], rec["ts"], rec["bar_type"])
        if key not in seen:
            seen.add(key)
            _insert_record(engine, rec["exchange"], rec["ticker"], rec["ts"], rec["bar_type"])

    # Deduplicate old_records by the same key for assertion purposes
    old_keys = set()
    deduped_old = []
    for rec in old_records:
        key = (rec["exchange"], rec["ticker"], rec["ts"], rec["bar_type"])
        if key not in old_keys:
            old_keys.add(key)
            deduped_old.append(rec)

    with tempfile.TemporaryDirectory() as tmp_dir:
        archive_dir = os.path.join(tmp_dir, "cold_storage")
        job = ArchivalJob(engine, archive_dir=archive_dir)
        job.run(retention_days=retention_days)

        archive_path = os.path.join(archive_dir, "ohlcv_archive.jsonl")
        archived_records = _load_archive(archive_path)

        # Build a set of (ticker, ts) tuples from the archive for lookup
        archived_keys = {(r["ticker"], r["ts"]) for r in archived_records}

        for rec in deduped_old:
            assert (rec["ticker"], rec["ts"]) in archived_keys, (
                f"Old record ticker={rec['ticker']!r} ts={rec['ts']} "
                f"(retention_days={retention_days}) was NOT found in cold storage "
                f"at {archive_path!r}. The record must remain retrievable via the "
                f"cold storage path (Requirement 8.5)."
            )

    engine.dispose()


# ---------------------------------------------------------------------------
# Property 23b: Old records are NOT deleted from the system entirely
# (they exist in cold storage — the system as a whole retains them)
# ---------------------------------------------------------------------------

@given(scenario=archival_scenario())
@settings(max_examples=100)
def test_property23_old_records_not_deleted_from_system_entirely(scenario):
    """Property 23: The archival process SHALL NOT delete records from the
    system entirely — records older than the retention threshold SHALL remain
    retrievable via the cold storage path after archival.

    # Feature: market-data-intelligence, Property 23: Archival instead of deletion
    # Validates: Requirements 8.5
    """
    import tempfile
    retention_days: int = scenario["retention_days"]
    old_records: list[dict] = scenario["old_records"]

    engine = _make_engine_for_archival()

    seen = set()
    for rec in old_records:
        key = (rec["exchange"], rec["ticker"], rec["ts"], rec["bar_type"])
        if key not in seen:
            seen.add(key)
            _insert_record(engine, rec["exchange"], rec["ticker"], rec["ts"], rec["bar_type"])

    with tempfile.TemporaryDirectory() as tmp_dir:
        archive_dir = os.path.join(tmp_dir, "cold_storage")
        job = ArchivalJob(engine, archive_dir=archive_dir)
        result = job.run(retention_days=retention_days)

        archive_path = os.path.join(archive_dir, "ohlcv_archive.jsonl")
        archived_records = _load_archive(archive_path)

        # The number of archived records must equal the number of unique old records inserted
        n_unique_old = len(seen)
        assert result["archived"] == n_unique_old, (
            f"ArchivalJob reported {result['archived']} archived records but "
            f"{n_unique_old} old records were inserted."
        )

        # Every archived record must be present in the cold storage file
        assert len(archived_records) == n_unique_old, (
            f"Cold storage file contains {len(archived_records)} records but "
            f"{n_unique_old} old records were expected. Records must NOT be "
            f"deleted from the system entirely (Requirement 8.5)."
        )

        # Each archived record must have all required fields (not truncated/corrupted)
        required_fields = {"exchange", "ticker", "ts", "bar_type", "open", "high", "low", "close", "volume"}
        for rec in archived_records:
            missing = required_fields - rec.keys()
            assert not missing, (
                f"Archived record is missing fields {missing!r}: {rec!r}. "
                f"Cold storage records must be fully retrievable."
            )

    engine.dispose()


# ---------------------------------------------------------------------------
# Property 23c: Records newer than the threshold are NOT archived
# ---------------------------------------------------------------------------

@given(scenario=archival_scenario())
@settings(max_examples=100)
def test_property23_new_records_not_archived(scenario):
    """Property 23 (negative case): Records whose timestamp is newer than the
    configured retention threshold SHALL NOT be moved to cold storage.

    # Feature: market-data-intelligence, Property 23: Archival instead of deletion
    # Validates: Requirements 8.5
    """
    import tempfile
    retention_days: int = scenario["retention_days"]
    new_records: list[dict] = scenario["new_records"]

    if not new_records:
        # Nothing to assert — skip
        return

    engine = _make_engine_for_archival()

    # Insert ONLY new records (no old records)
    seen = set()
    for rec in new_records:
        key = (rec["exchange"], rec["ticker"], rec["ts"], rec["bar_type"])
        if key not in seen:
            seen.add(key)
            _insert_record(engine, rec["exchange"], rec["ticker"], rec["ts"], rec["bar_type"])

    with tempfile.TemporaryDirectory() as tmp_dir:
        archive_dir = os.path.join(tmp_dir, "cold_storage")
        job = ArchivalJob(engine, archive_dir=archive_dir)
        result = job.run(retention_days=retention_days)

        assert result["archived"] == 0, (
            f"ArchivalJob archived {result['archived']} records but all inserted "
            f"records are newer than the {retention_days}-day retention threshold. "
            f"New records must NOT be archived (Requirement 8.5)."
        )

        archive_path = os.path.join(archive_dir, "ohlcv_archive.jsonl")
        archived_records = _load_archive(archive_path)
        assert len(archived_records) == 0, (
            f"Cold storage file contains {len(archived_records)} records but no "
            f"records should have been archived (all are newer than threshold)."
        )

    engine.dispose()
