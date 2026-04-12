"""Tests for BackfillCollector."""

from __future__ import annotations

from datetime import date
from unittest.mock import MagicMock
import uuid

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from collector.backfill_collector import BackfillCollector
from collector.client import CollectorFetchError
from models import CollectorError
from normaliser.normaliser import Normaliser
from store.database import Base
from store.db_models import BackfillJobRow
from store.raw_payload_store import RawPayloadStore
from store.store import Store


VALID_OHLCV = {
    "ticker": "0700.HK",
    "timestamp": 1700000000000,
    "open": "100.0",
    "high": "105.0",
    "low": "99.0",
    "close": "103.0",
    "volume": 1000,
    "bar_type": "1d",
}


def _make_engine():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    return engine


def _make_collector(client, engine, raw_store=None):
    raw_store = raw_store or MagicMock(spec=RawPayloadStore)
    return BackfillCollector(
        client=client,
        raw_store=raw_store,
        normaliser=Normaliser(),
        store=Store(engine),
        source="test_source",
        exchange="HKEX",
        base_url="https://api.example.com",
        engine=engine,
    )


def test_backfill_writes_records_for_date_range():
    """Mock client returns valid OHLCV for each date; assert records are written."""
    client = MagicMock()
    client.fetch.return_value = VALID_OHLCV
    engine = _make_engine()
    collector = _make_collector(client, engine)

    result = collector.run(
        ticker="0700.HK",
        from_date=date(2024, 1, 1),
        to_date=date(2024, 1, 3),
    )

    # 3 days in range, each returns valid data — but same timestamp so only 1 unique row inserted
    assert result.records_fetched >= 1
    assert result.records_failed == 0
    # client called once per day
    assert client.fetch.call_count == 3


def test_backfill_logs_gap_when_empty_response(caplog):
    """Mock returns empty dict; assert records_fetched=0 and gap is logged."""
    import logging

    client = MagicMock()
    client.fetch.return_value = {}
    engine = _make_engine()
    collector = _make_collector(client, engine)

    with caplog.at_level(logging.WARNING, logger="collector"):
        result = collector.run(
            ticker="0700.HK",
            from_date=date(2024, 1, 1),
            to_date=date(2024, 1, 1),
        )

    assert result.records_fetched == 0
    assert "GAP" in caplog.text


def test_backfill_job_log_written_on_completion():
    """Assert BackfillJobRow status='completed' after run."""
    client = MagicMock()
    client.fetch.return_value = VALID_OHLCV
    engine = _make_engine()
    collector = _make_collector(client, engine)

    result = collector.run(
        ticker="0700.HK",
        from_date=date(2024, 1, 1),
        to_date=date(2024, 1, 2),
    )

    with Session(engine) as session:
        row = session.get(BackfillJobRow, uuid.UUID(result.job_id))

    assert row is not None
    assert row.status == "completed"
    assert row.completed_at is not None
    assert row.records_written is not None
