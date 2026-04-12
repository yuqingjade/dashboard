"""Tests for UniverseCollector."""

from __future__ import annotations

from datetime import date
from unittest.mock import MagicMock

import pytest
from sqlalchemy import create_engine

from collector.universe_collector import UniverseCollector
from models import OHLCVRecord
from normaliser.normaliser import Normaliser
from store.database import Base
from store.db_models import UniverseMembershipRow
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


@pytest.fixture()
def engine():
    eng = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(eng)
    return eng


@pytest.fixture()
def collector(engine):
    client = MagicMock()
    raw_store = MagicMock(spec=RawPayloadStore)
    normaliser = Normaliser()
    store = Store(engine)
    return UniverseCollector(
        client=client,
        raw_store=raw_store,
        normaliser=normaliser,
        store=store,
        engine=engine,
    ), client


def test_collect_daily_returns_records(collector):
    uc, client = collector
    client.fetch.return_value = {
        "tickers": [
            {"ticker": "0700.HK", "exchange": "HKEX", "ohlcv": VALID_OHLCV},
        ]
    }

    records = uc.collect_daily("Sector_Universe", "12345678-1234-5678-1234-567812345678")

    assert len(records) == 1
    assert isinstance(records[0], OHLCVRecord)
    assert records[0].ticker == "0700.HK"
    assert records[0].exchange == "HKEX"


def test_update_membership_adds_new_tickers(engine):
    uc = UniverseCollector(
        client=MagicMock(),
        raw_store=MagicMock(spec=RawPayloadStore),
        normaliser=Normaliser(),
        store=Store(engine),
        engine=engine,
    )

    uc.update_membership("Market_Universe", ["AAPL", "MSFT"], date(2024, 1, 1))

    from sqlalchemy.orm import Session
    with Session(engine) as session:
        rows = session.query(UniverseMembershipRow).filter_by(universe_id="Market_Universe").all()

    tickers = {r.ticker for r in rows}
    assert tickers == {"AAPL", "MSFT"}
    assert all(r.effective_from == date(2024, 1, 1) for r in rows)
    assert all(r.effective_to is None for r in rows)


def test_update_membership_closes_removed_tickers(engine):
    uc = UniverseCollector(
        client=MagicMock(),
        raw_store=MagicMock(spec=RawPayloadStore),
        normaliser=Normaliser(),
        store=Store(engine),
        engine=engine,
    )

    # Seed initial membership
    uc.update_membership("Sector_Universe", ["AAPL", "MSFT", "GOOG"], date(2024, 1, 1))

    # GOOG removed, TSLA added
    uc.update_membership("Sector_Universe", ["AAPL", "MSFT", "TSLA"], date(2024, 2, 1))

    from sqlalchemy.orm import Session
    with Session(engine) as session:
        rows = session.query(UniverseMembershipRow).filter_by(universe_id="Sector_Universe").all()

    by_ticker = {r.ticker: r for r in rows}

    # GOOG should be closed
    assert by_ticker["GOOG"].effective_to == date(2024, 2, 1)
    # AAPL and MSFT remain open
    assert by_ticker["AAPL"].effective_to is None
    assert by_ticker["MSFT"].effective_to is None
    # TSLA added
    assert by_ticker["TSLA"].effective_from == date(2024, 2, 1)
    assert by_ticker["TSLA"].effective_to is None
