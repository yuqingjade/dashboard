"""Property test for universe query correctness (Property 9).

Feature: market-data-intelligence, Property 9: Universe query correctness
Validates: Requirements 3.5
"""

from __future__ import annotations

import datetime
from decimal import Decimal

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from models import OHLCVRecord
from store.database import Base
from store.db_models import OHLCVRow, UniverseMembershipRow
from store.store import Store

# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------

_EXCHANGES = st.sampled_from(["HKEX", "SSE"])
_BAR_TYPES = st.sampled_from(["tick", "1m", "1d"])
_PRICES = st.decimals(
    min_value="0.01", max_value="9999.99", places=2,
    allow_nan=False, allow_infinity=False,
)
_VOLUMES = st.integers(min_value=1, max_value=10_000_000)

# Timestamps: 2020-01-01 00:00:00 UTC  →  2025-01-01 00:00:00 UTC  (ms)
_TS_MIN = 1_577_836_800_000
_TS_MAX = 1_735_689_600_000

# Dates matching the timestamp range above
_DATE_MIN = datetime.date(2020, 1, 1)
_DATE_MAX = datetime.date(2025, 1, 1)


def _ts_to_date(ts_ms: int) -> datetime.date:
    return datetime.date.fromtimestamp(ts_ms / 1000)


@st.composite
def universe_scenario(draw):
    """Generate a self-consistent universe scenario.

    Returns a dict with:
      universe_id   – the universe being queried
      memberships   – list of (ticker, effective_from, effective_to | None)
      ohlcv_records – list of OHLCVRecord to seed the store
      from_ts       – query lower bound (ms)
      to_ts         – query upper bound (ms)  (>= from_ts)
    """
    universe_id = draw(st.sampled_from(["sector", "market_hsi", "market_sse"]))

    # Draw a query window
    from_ts = draw(st.integers(min_value=_TS_MIN, max_value=_TS_MAX - 86_400_000))
    to_ts = draw(st.integers(min_value=from_ts, max_value=min(from_ts + 30 * 86_400_000, _TS_MAX)))

    from_date = _ts_to_date(from_ts)
    to_date = _ts_to_date(to_ts)

    # Draw a small pool of tickers
    num_tickers = draw(st.integers(min_value=1, max_value=6))
    tickers = draw(
        st.lists(
            st.text(alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.", min_size=3, max_size=8),
            min_size=num_tickers,
            max_size=num_tickers,
            unique=True,
        )
    )

    # For each ticker decide membership window
    memberships = []
    active_tickers: set[str] = set()
    for ticker in tickers:
        # effective_from: somewhere between DATE_MIN and to_date
        eff_from = draw(
            st.dates(min_value=_DATE_MIN, max_value=to_date)
        )
        # effective_to: None (still active) or a date >= eff_from
        has_end = draw(st.booleans())
        if has_end:
            eff_to = draw(st.dates(min_value=eff_from, max_value=_DATE_MAX))
        else:
            eff_to = None

        memberships.append((ticker, eff_from, eff_to))

        # A ticker is "active" during [from_date, to_date] if:
        #   eff_from <= to_date  AND  (eff_to is None OR eff_to >= from_date)
        if eff_from <= to_date and (eff_to is None or eff_to >= from_date):
            active_tickers.add(ticker)

    # Generate OHLCV records: some inside the query window, some outside
    ohlcv_records: list[OHLCVRecord] = []
    for ticker in tickers:
        num_records = draw(st.integers(min_value=0, max_value=5))
        for _ in range(num_records):
            # Randomly place inside or outside the window
            inside = draw(st.booleans())
            if inside:
                ts = draw(st.integers(min_value=from_ts, max_value=to_ts))
            else:
                # Outside: either before from_ts or after to_ts
                side = draw(st.booleans())
                if side and from_ts > _TS_MIN:
                    ts = draw(st.integers(min_value=_TS_MIN, max_value=from_ts - 1))
                elif to_ts < _TS_MAX:
                    ts = draw(st.integers(min_value=to_ts + 1, max_value=_TS_MAX))
                else:
                    ts = draw(st.integers(min_value=from_ts, max_value=to_ts))

            exchange = draw(_EXCHANGES)
            bar_type = draw(_BAR_TYPES)
            open_ = draw(_PRICES)
            high = draw(_PRICES)
            low = draw(_PRICES)
            close = draw(_PRICES)
            volume = draw(_VOLUMES)

            ohlcv_records.append(
                OHLCVRecord(
                    exchange=exchange,
                    ticker=ticker,
                    timestamp=ts,
                    open=open_,
                    high=high,
                    low=low,
                    close=close,
                    volume=volume,
                    bar_type=bar_type,
                )
            )

    return {
        "universe_id": universe_id,
        "memberships": memberships,
        "ohlcv_records": ohlcv_records,
        "from_ts": from_ts,
        "to_ts": to_ts,
        "active_tickers": active_tickers,
    }


# ---------------------------------------------------------------------------
# Property 9: Universe query correctness
# ---------------------------------------------------------------------------

@given(scenario=universe_scenario())
@settings(max_examples=100)
def test_property9_universe_query_correctness(scenario):
    """Property 9: Universe query correctness.

    For any universe identifier and date-time range, a universe query SHALL
    return all and only the OHLCV Data_Points whose ticker belongs to that
    universe during the queried period and whose timestamp falls within the
    specified range.

    Feature: market-data-intelligence, Property 9: Universe query correctness
    Validates: Requirements 3.5
    """
    universe_id = scenario["universe_id"]
    memberships = scenario["memberships"]
    ohlcv_records = scenario["ohlcv_records"]
    from_ts = scenario["from_ts"]
    to_ts = scenario["to_ts"]
    active_tickers = scenario["active_tickers"]

    # Fresh in-memory DB per run
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    store = Store(engine)

    # Seed universe membership
    with Session(engine) as session:
        for ticker, eff_from, eff_to in memberships:
            session.add(UniverseMembershipRow(
                universe_id=universe_id,
                ticker=ticker,
                effective_from=eff_from,
                effective_to=eff_to,
            ))
        session.commit()

    # Deduplicate OHLCV records on (exchange, ticker, ts, bar_type) before
    # inserting so our expected set matches what the store will actually hold.
    seen_keys: set[tuple] = set()
    unique_records: list[OHLCVRecord] = []
    for r in ohlcv_records:
        key = (r.exchange, r.ticker, r.timestamp, r.bar_type)
        if key not in seen_keys:
            seen_keys.add(key)
            unique_records.append(r)

    store.write_ohlcv(unique_records)

    # Compute the expected result set from the seeded data
    expected = [
        r for r in unique_records
        if r.ticker in active_tickers and from_ts <= r.timestamp <= to_ts
    ]
    expected_keys = {(r.exchange, r.ticker, r.timestamp, r.bar_type) for r in expected}

    # Execute the query under test
    result = store.query_universe(universe_id, from_ts=from_ts, to_ts=to_ts)
    result_keys = {(r.exchange, r.ticker, r.timestamp, r.bar_type) for r in result}

    # 1. No spurious records: every returned record must be in the expected set
    spurious = result_keys - expected_keys
    assert not spurious, (
        f"query_universe returned unexpected records: {spurious}\n"
        f"active_tickers={active_tickers}, from_ts={from_ts}, to_ts={to_ts}"
    )

    # 2. No missing records: every expected record must appear in the result
    missing = expected_keys - result_keys
    assert not missing, (
        f"query_universe omitted qualifying records: {missing}\n"
        f"active_tickers={active_tickers}, from_ts={from_ts}, to_ts={to_ts}"
    )

    # 3. All returned timestamps are within [from_ts, to_ts]
    for r in result:
        assert from_ts <= r.timestamp <= to_ts, (
            f"Returned record timestamp {r.timestamp} is outside "
            f"[{from_ts}, {to_ts}]"
        )

    # 4. All returned tickers belong to the active universe membership
    for r in result:
        assert r.ticker in active_tickers, (
            f"Returned ticker {r.ticker!r} is not active in universe "
            f"{universe_id!r} during [{from_ts}, {to_ts}]"
        )

    engine.dispose()
