"""Property-based tests for universe membership change recording (Property 8).

# Feature: market-data-intelligence, Property 8: Universe membership change recording
# Validates: Requirements 3.4
"""

from __future__ import annotations

import datetime
from decimal import Decimal
from unittest.mock import MagicMock

from hypothesis import given, settings
from hypothesis import strategies as st
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from collector.universe_collector import UniverseCollector
from models import OHLCVRecord
from normaliser.normaliser import Normaliser
from store.database import Base
from store.db_models import UniverseMembershipRow
from store.raw_payload_store import RawPayloadStore
from store.store import Store

# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------

_UNIVERSE_IDS = st.sampled_from(["sector", "market_hsi", "market_sse"])

_TICKER_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"

_ticker_strategy = st.text(
    alphabet=_TICKER_ALPHABET,
    min_size=2,
    max_size=8,
)

# Use a fixed pool of short ticker names to keep the test fast and readable
_TICKER_POOL = [
    "AAPL", "MSFT", "GOOG", "TSLA", "AMZN",
    "BABA", "NVDA", "META", "NFLX", "ORCL",
]

_DATE_MIN = datetime.date(2020, 1, 1)
_DATE_MAX = datetime.date(2025, 12, 31)

# Timestamps: 2020-01-01 00:00:00 UTC → 2025-12-31 00:00:00 UTC (ms)
_TS_MIN = 1_577_836_800_000
_TS_MAX = 1_767_225_600_000

_PRICES = st.decimals(
    min_value="0.01", max_value="9999.99", places=2,
    allow_nan=False, allow_infinity=False,
)
_VOLUMES = st.integers(min_value=1, max_value=10_000_000)
_EXCHANGES = st.sampled_from(["HKEX", "SSE"])
_BAR_TYPES = st.sampled_from(["tick", "1m", "1d"])


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_engine():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    return engine


def _make_universe_collector(engine) -> UniverseCollector:
    return UniverseCollector(
        client=MagicMock(),
        raw_store=MagicMock(spec=RawPayloadStore),
        normaliser=Normaliser(),
        store=Store(engine),
        engine=engine,
    )


def _make_ohlcv_record(ticker: str, ts: int, exchange: str = "HKEX") -> OHLCVRecord:
    return OHLCVRecord(
        exchange=exchange,
        ticker=ticker,
        timestamp=ts,
        open=Decimal("10.00"),
        high=Decimal("11.00"),
        low=Decimal("9.50"),
        close=Decimal("10.50"),
        volume=1000,
        bar_type="1d",
    )


def _active_rows(session: Session, universe_id: str) -> list[UniverseMembershipRow]:
    return (
        session.query(UniverseMembershipRow)
        .filter_by(universe_id=universe_id, effective_to=None)
        .all()
    )


def _all_rows(session: Session, universe_id: str) -> list[UniverseMembershipRow]:
    return (
        session.query(UniverseMembershipRow)
        .filter_by(universe_id=universe_id)
        .all()
    )


# ---------------------------------------------------------------------------
# Property 8: Universe membership change recording — addition
# ---------------------------------------------------------------------------

@given(
    universe_id=_UNIVERSE_IDS,
    tickers=st.lists(
        st.sampled_from(_TICKER_POOL),
        min_size=1,
        max_size=6,
        unique=True,
    ),
    effective_date=st.dates(min_value=_DATE_MIN, max_value=_DATE_MAX),
)
@settings(max_examples=100)
def test_property8_addition_creates_membership_row_with_null_effective_to(
    universe_id, tickers, effective_date
):
    """Property 8 (addition): When a constituent is added to a universe,
    the system SHALL record a universe_membership row with effective_from set
    to the addition date and effective_to NULL (currently active).

    # Feature: market-data-intelligence, Property 8: Universe membership change recording
    # Validates: Requirements 3.4
    """
    engine = _make_engine()
    uc = _make_universe_collector(engine)

    uc.update_membership(universe_id, tickers, effective_date)

    with Session(engine) as session:
        rows = _all_rows(session, universe_id)

    row_by_ticker = {r.ticker: r for r in rows}

    # Every added ticker must have a membership row
    for ticker in tickers:
        assert ticker in row_by_ticker, (
            f"No universe_membership row found for ticker={ticker!r} "
            f"in universe={universe_id!r} after addition"
        )
        row = row_by_ticker[ticker]
        assert row.effective_from == effective_date, (
            f"effective_from mismatch for ticker={ticker!r}: "
            f"expected {effective_date}, got {row.effective_from}"
        )
        assert row.effective_to is None, (
            f"effective_to should be NULL for newly added ticker={ticker!r}, "
            f"got {row.effective_to}"
        )

    engine.dispose()


# ---------------------------------------------------------------------------
# Property 8: Universe membership change recording — removal
# ---------------------------------------------------------------------------

@given(
    universe_id=_UNIVERSE_IDS,
    initial_tickers=st.lists(
        st.sampled_from(_TICKER_POOL),
        min_size=2,
        max_size=6,
        unique=True,
    ),
    add_date_offset=st.integers(min_value=0, max_value=300),
    remove_date_offset=st.integers(min_value=1, max_value=100),
)
@settings(max_examples=100)
def test_property8_removal_sets_effective_to_and_historical_records_remain_queryable(
    universe_id, initial_tickers, add_date_offset, remove_date_offset
):
    """Property 8 (removal): When a constituent is removed from a universe,
    the system SHALL set effective_to on the membership row to the removal date,
    and historical OHLCV records for that ticker SHALL remain queryable.

    # Feature: market-data-intelligence, Property 8: Universe membership change recording
    # Validates: Requirements 3.4
    """
    add_date = _DATE_MIN + datetime.timedelta(days=add_date_offset)
    remove_date = add_date + datetime.timedelta(days=remove_date_offset)

    # Split tickers: keep at least one, remove at least one
    keep_tickers = initial_tickers[: max(1, len(initial_tickers) // 2)]
    remove_tickers = initial_tickers[len(keep_tickers):]

    if not remove_tickers:
        # Nothing to remove — skip this draw (shouldn't happen given min_size=2)
        return

    engine = _make_engine()
    store = Store(engine)
    uc = _make_universe_collector(engine)

    # Step 1: add all tickers on add_date
    uc.update_membership(universe_id, initial_tickers, add_date)

    # Step 2: seed historical OHLCV records for the tickers that will be removed
    add_ts = int(
        datetime.datetime.combine(add_date, datetime.time.min, tzinfo=datetime.timezone.utc).timestamp()
    ) * 1000
    historical_records = [_make_ohlcv_record(t, add_ts) for t in remove_tickers]
    store.write_ohlcv(historical_records)

    # Step 3: remove tickers by updating membership to only keep_tickers
    uc.update_membership(universe_id, keep_tickers, remove_date)

    with Session(engine) as session:
        all_rows = _all_rows(session, universe_id)

    row_by_ticker = {r.ticker: r for r in all_rows}

    # Removed tickers must have effective_to set to remove_date
    for ticker in remove_tickers:
        assert ticker in row_by_ticker, (
            f"Membership row for removed ticker={ticker!r} is missing entirely "
            f"(should be retained with effective_to set)"
        )
        row = row_by_ticker[ticker]
        assert row.effective_to == remove_date, (
            f"effective_to for removed ticker={ticker!r} should be {remove_date}, "
            f"got {row.effective_to}"
        )

    # Kept tickers must still be active (effective_to NULL)
    for ticker in keep_tickers:
        assert ticker in row_by_ticker, (
            f"Membership row for kept ticker={ticker!r} is missing"
        )
        row = row_by_ticker[ticker]
        assert row.effective_to is None, (
            f"effective_to for kept ticker={ticker!r} should be NULL, "
            f"got {row.effective_to}"
        )

    # Historical OHLCV records for removed tickers must remain queryable
    # Query a wide window that covers add_ts
    query_from = add_ts - 1
    query_to = add_ts + 1
    for ticker in remove_tickers:
        results = store.query_ohlcv(
            ticker=ticker,
            exchange="HKEX",
            from_ts=query_from,
            to_ts=query_to,
        )
        assert len(results) >= 1, (
            f"Historical OHLCV records for removed ticker={ticker!r} are no longer "
            f"queryable after removal from universe={universe_id!r}"
        )
        assert results[0].ticker == ticker, (
            f"Queried OHLCV record ticker mismatch: expected {ticker!r}, "
            f"got {results[0].ticker!r}"
        )

    engine.dispose()
