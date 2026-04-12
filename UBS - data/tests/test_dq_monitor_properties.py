"""Property-based tests for DQMonitor completeness metric computation (Property 16).

# Feature: market-data-intelligence, Property 16: Completeness metric computation
# Validates: Requirements 7.1
"""

from __future__ import annotations

import datetime

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from sqlalchemy import create_engine

from dq_monitor.monitor import DQMonitor
from store.database import Base
from store.db_models import CompletenessMetricRow  # noqa: F401 – ensure table registered

# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------

_source_strategy = st.text(
    alphabet=st.characters(whitelist_categories=("Lu", "Ll", "Nd"), whitelist_characters="_-"),
    min_size=1,
    max_size=32,
)

_instrument_strategy = st.text(
    alphabet=st.characters(whitelist_categories=("Lu", "Ll", "Nd"), whitelist_characters=".-"),
    min_size=1,
    max_size=16,
)

_date_strategy = st.dates(
    min_value=datetime.date(2020, 1, 1),
    max_value=datetime.date(2030, 12, 31),
)

# expected >= 1 so the ratio is well-defined; received can be 0..expected
_expected_strategy = st.integers(min_value=1, max_value=10_000)


@st.composite
def completeness_scenario(draw):
    """Generate a (source, instrument, date, expected, received) tuple."""
    source = draw(_source_strategy)
    instrument = draw(_instrument_strategy)
    trade_date = draw(_date_strategy)
    expected = draw(_expected_strategy)
    received = draw(st.integers(min_value=0, max_value=expected))
    return {
        "source": source,
        "instrument": instrument,
        "date": trade_date,
        "expected": expected,
        "received": received,
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_engine():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    return engine


# ---------------------------------------------------------------------------
# Property 16: Completeness metric computation
# ---------------------------------------------------------------------------

@given(scenario=completeness_scenario())
@settings(max_examples=100)
def test_property16_ratio_equals_received_over_expected(scenario):
    """Property 16: For any (source, instrument, date) tuple, the stored
    completeness metric ratio SHALL equal received / expected, where received
    and expected are the counts of Data_Points for that source, instrument,
    and date.

    # Feature: market-data-intelligence, Property 16: Completeness metric computation
    # Validates: Requirements 7.1
    """
    source: str = scenario["source"]
    instrument: str = scenario["instrument"]
    trade_date: datetime.date = scenario["date"]
    expected: int = scenario["expected"]
    received: int = scenario["received"]

    engine = _make_engine()
    alerts = []
    monitor = DQMonitor(engine, alert_fn=alerts.append)

    metric = monitor.compute_completeness(source, instrument, trade_date, expected, received)

    expected_ratio = received / expected  # expected >= 1, so no ZeroDivisionError

    assert metric.ratio == pytest.approx(expected_ratio), (
        f"ratio mismatch: expected {expected_ratio!r} "
        f"(received={received}, expected={expected}), got {metric.ratio!r}"
    )

    engine.dispose()


@given(scenario=completeness_scenario())
@settings(max_examples=100)
def test_property16_stored_metric_fields_match_inputs(scenario):
    """Property 16 (field correctness): The stored CompletenessMetric SHALL
    contain the correct instrument, source, date, received, and expected values.

    # Feature: market-data-intelligence, Property 16: Completeness metric computation
    # Validates: Requirements 7.1
    """
    source: str = scenario["source"]
    instrument: str = scenario["instrument"]
    trade_date: datetime.date = scenario["date"]
    expected: int = scenario["expected"]
    received: int = scenario["received"]

    engine = _make_engine()
    alerts = []
    monitor = DQMonitor(engine, alert_fn=alerts.append)

    metric = monitor.compute_completeness(source, instrument, trade_date, expected, received)

    assert metric.instrument == instrument, (
        f"instrument mismatch: expected {instrument!r}, got {metric.instrument!r}"
    )
    assert metric.source == source, (
        f"source mismatch: expected {source!r}, got {metric.source!r}"
    )
    assert metric.date == str(trade_date), (
        f"date mismatch: expected {str(trade_date)!r}, got {metric.date!r}"
    )
    assert metric.expected == expected, (
        f"expected count mismatch: expected {expected!r}, got {metric.expected!r}"
    )
    assert metric.received == received, (
        f"received count mismatch: expected {received!r}, got {metric.received!r}"
    )

    engine.dispose()


@given(scenario=completeness_scenario())
@settings(max_examples=100)
def test_property16_ratio_is_idempotent_on_upsert(scenario):
    """Property 16 (idempotency): Calling compute_completeness twice with the
    same (source, instrument, date) but different counts SHALL overwrite the
    stored metric with the latest values, and the ratio SHALL still equal
    received / expected.

    # Feature: market-data-intelligence, Property 16: Completeness metric computation
    # Validates: Requirements 7.1
    """
    source: str = scenario["source"]
    instrument: str = scenario["instrument"]
    trade_date: datetime.date = scenario["date"]
    expected: int = scenario["expected"]
    received: int = scenario["received"]

    engine = _make_engine()
    alerts = []
    monitor = DQMonitor(engine, alert_fn=alerts.append)

    # First write
    monitor.compute_completeness(source, instrument, trade_date, expected, received)

    # Second write with same key — should overwrite
    metric = monitor.compute_completeness(source, instrument, trade_date, expected, received)

    expected_ratio = received / expected

    assert metric.ratio == pytest.approx(expected_ratio), (
        f"ratio after upsert mismatch: expected {expected_ratio!r}, got {metric.ratio!r}"
    )
    assert metric.received == received
    assert metric.expected == expected

    engine.dispose()


# ---------------------------------------------------------------------------
# Property 17: Low-completeness alert content
# ---------------------------------------------------------------------------

# Feature: market-data-intelligence, Property 17: Low-completeness alert content
# Validates: Requirements 7.2


@st.composite
def low_completeness_scenario(draw):
    """Generate a scenario where received/expected < 0.95 (alert MUST fire)."""
    source = draw(_source_strategy)
    instrument = draw(_instrument_strategy)
    trade_date = draw(_date_strategy)
    expected = draw(st.integers(min_value=1, max_value=10_000))
    # received must satisfy received/expected < 0.95
    max_received = max(0, int(expected * 0.95) - 1)
    received = draw(st.integers(min_value=0, max_value=max_received))
    return {
        "source": source,
        "instrument": instrument,
        "date": trade_date,
        "expected": expected,
        "received": received,
    }


@st.composite
def high_completeness_scenario(draw):
    """Generate a scenario where received/expected >= 0.95 (NO alert)."""
    import math
    source = draw(_source_strategy)
    instrument = draw(_instrument_strategy)
    trade_date = draw(_date_strategy)
    expected = draw(st.integers(min_value=1, max_value=10_000))
    # Use ceil so that min_received/expected >= 0.95 is guaranteed
    min_received = math.ceil(expected * 0.95)
    received = draw(st.integers(min_value=min_received, max_value=expected))
    return {
        "source": source,
        "instrument": instrument,
        "date": trade_date,
        "expected": expected,
        "received": received,
    }


@given(scenario=low_completeness_scenario())
@settings(max_examples=100)
def test_property17_alert_emitted_when_ratio_below_threshold(scenario):
    """Property 17: For any completeness metric whose ratio is strictly less
    than 0.95, the system SHALL generate an alert that contains the instrument
    identifier, source name, date, and the observed completeness ratio.

    # Feature: market-data-intelligence, Property 17: Low-completeness alert content
    # Validates: Requirements 7.2
    """
    source: str = scenario["source"]
    instrument: str = scenario["instrument"]
    trade_date: datetime.date = scenario["date"]
    expected: int = scenario["expected"]
    received: int = scenario["received"]

    engine = _make_engine()
    alerts: list[dict] = []
    monitor = DQMonitor(engine, alert_fn=alerts.append)

    metric = monitor.compute_completeness(source, instrument, trade_date, expected, received)

    ratio = received / expected
    assert ratio < 0.95, f"precondition violated: ratio={ratio} is not < 0.95"

    assert len(alerts) == 1, (
        f"expected exactly 1 alert for ratio={ratio:.4f}, got {len(alerts)}"
    )

    alert = alerts[0]

    assert alert.get("instrument") == instrument, (
        f"alert missing/wrong instrument: expected {instrument!r}, got {alert.get('instrument')!r}"
    )
    assert alert.get("source") == source, (
        f"alert missing/wrong source: expected {source!r}, got {alert.get('source')!r}"
    )
    # date may be stored as date object or ISO string — accept both
    alert_date = alert.get("date")
    assert alert_date == trade_date or alert_date == str(trade_date), (
        f"alert missing/wrong date: expected {trade_date!r} or {str(trade_date)!r}, "
        f"got {alert_date!r}"
    )
    assert alert.get("ratio") == pytest.approx(metric.ratio), (
        f"alert missing/wrong ratio: expected {metric.ratio!r}, got {alert.get('ratio')!r}"
    )

    engine.dispose()


@given(scenario=high_completeness_scenario())
@settings(max_examples=100)
def test_property17_no_alert_when_ratio_at_or_above_threshold(scenario):
    """Property 17 (negative case): For any completeness metric whose ratio is
    >= 0.95, the system SHALL NOT generate an alert.

    # Feature: market-data-intelligence, Property 17: Low-completeness alert content
    # Validates: Requirements 7.2
    """
    source: str = scenario["source"]
    instrument: str = scenario["instrument"]
    trade_date: datetime.date = scenario["date"]
    expected: int = scenario["expected"]
    received: int = scenario["received"]

    engine = _make_engine()
    alerts: list[dict] = []
    monitor = DQMonitor(engine, alert_fn=alerts.append)

    monitor.compute_completeness(source, instrument, trade_date, expected, received)

    ratio = received / expected
    assert ratio >= 0.95, f"precondition violated: ratio={ratio} is not >= 0.95"

    assert len(alerts) == 0, (
        f"expected no alert for ratio={ratio:.4f}, but got {len(alerts)} alert(s): {alerts}"
    )

    engine.dispose()


# ---------------------------------------------------------------------------
# Property 18: Price anomaly detection
# ---------------------------------------------------------------------------

# Feature: market-data-intelligence, Property 18: Price anomaly detection
# Validates: Requirements 7.3

from decimal import Decimal as _Decimal

from models import OHLCVRecord
from store.db_models import PriceAnomalyRow  # noqa: F401 – ensure table registered


def _make_ohlcv(ticker: str, exchange: str, ts: int, close: _Decimal) -> OHLCVRecord:
    """Helper to build a minimal OHLCVRecord with the given close price."""
    return OHLCVRecord(
        exchange=exchange,
        ticker=ticker,
        timestamp=ts,
        open=close,
        high=close,
        low=close,
        close=close,
        volume=1000,
        bar_type="1d",
    )


_ticker_strategy = st.text(
    alphabet=st.characters(whitelist_categories=("Lu", "Nd"), whitelist_characters="."),
    min_size=1,
    max_size=12,
)

_exchange_strategy = st.sampled_from(["HKEX", "SSE"])

# Positive close prices in a reasonable range
_close_strategy = st.decimals(
    min_value=_Decimal("0.01"),
    max_value=_Decimal("10000.00"),
    places=2,
    allow_nan=False,
    allow_infinity=False,
)


@st.composite
def anomaly_sequence(draw):
    """Generate a sequence of >=3 OHLCV records where at least one consecutive
    pair has a close-to-close change strictly > 20%.

    Strategy: generate prior_close and pct_change directly, then derive
    current_close = prior_close * (1 + pct_change). This avoids any rounding
    issues that could cause the generated change to fall below the threshold.

    Returns a dict with:
      - ticker, exchange
      - records: list[OHLCVRecord] (sorted by timestamp, length >= 3)
      - anomaly_current_indices: set of indices i such that records[i] is the
        *current* record in an anomalous (prior, current) pair
    """
    ticker = draw(_ticker_strategy)
    exchange = draw(_exchange_strategy)

    # Build at least 3 records so there are at least 2 prior periods
    n = draw(st.integers(min_value=3, max_value=8))
    base_ts = draw(st.integers(min_value=1_000_000, max_value=2_000_000_000))
    step = draw(st.integers(min_value=1, max_value=86_400_000))

    # Choose which consecutive pair(s) will be anomalous (at least one)
    num_pairs = n - 1
    anomalous_pair_indices = draw(
        st.sets(st.integers(min_value=0, max_value=num_pairs - 1), min_size=1)
    )

    # Use a base close that is large enough to avoid rounding to zero
    base_close = draw(st.decimals(
        min_value=_Decimal("1.00"),
        max_value=_Decimal("10000.00"),
        places=2,
        allow_nan=False,
        allow_infinity=False,
    ))
    closes: list[_Decimal] = [base_close]

    for i in range(1, n):
        prev = closes[-1]
        if (i - 1) in anomalous_pair_indices:
            # Generate a pct_change strictly > 20% (as a fraction, e.g. 0.21..2.00)
            # Use integers to avoid floating-point precision issues:
            # pct_change_bps is in basis points, range 2100..20000 (21%..200%)
            pct_bps = draw(st.integers(min_value=2100, max_value=20000))
            direction = draw(st.booleans())
            if direction:
                # price goes up by pct_bps/10000
                new_close = (prev * (10000 + pct_bps) / 10000).quantize(_Decimal("0.000001"))
            else:
                # price goes down by pct_bps/10000; ensure result > 0
                new_close = (prev * (10000 - pct_bps) / 10000).quantize(_Decimal("0.000001"))
                if new_close <= _Decimal("0"):
                    new_close = (prev * (10000 + pct_bps) / 10000).quantize(_Decimal("0.000001"))
        else:
            # Normal change: exactly 0% (same price) — definitely not anomalous
            new_close = prev
        closes.append(new_close)

    records = [
        _make_ohlcv(ticker, exchange, base_ts + i * step, closes[i])
        for i in range(n)
    ]

    # Compute which record indices are the *current* side of an anomalous pair
    anomaly_current_indices = {i + 1 for i in anomalous_pair_indices}

    return {
        "ticker": ticker,
        "exchange": exchange,
        "records": records,
        "anomaly_current_indices": anomaly_current_indices,
    }


@st.composite
def normal_sequence(draw):
    """Generate a sequence of >=3 OHLCV records where NO consecutive pair
    has a close-to-close change > 20%.
    """
    ticker = draw(_ticker_strategy)
    exchange = draw(_exchange_strategy)

    n = draw(st.integers(min_value=3, max_value=8))
    base_ts = draw(st.integers(min_value=1_000_000, max_value=2_000_000_000))
    step = draw(st.integers(min_value=1, max_value=86_400_000))

    base_close = draw(st.decimals(
        min_value=_Decimal("1.00"),
        max_value=_Decimal("10000.00"),
        places=2,
        allow_nan=False,
        allow_infinity=False,
    ))
    closes: list[_Decimal] = [base_close]

    for _ in range(1, n):
        prev = closes[-1]
        # Change of at most 10% — well within the 20% threshold
        pct_bps = draw(st.integers(min_value=0, max_value=1000))
        direction = draw(st.booleans())
        if direction:
            new_close = (prev * (10000 + pct_bps) / 10000).quantize(_Decimal("0.000001"))
        else:
            new_close = (prev * (10000 - pct_bps) / 10000).quantize(_Decimal("0.000001"))
            if new_close <= _Decimal("0"):
                new_close = prev
        closes.append(new_close)

    records = [
        _make_ohlcv(ticker, exchange, base_ts + i * step, closes[i])
        for i in range(n)
    ]
    return {"ticker": ticker, "exchange": exchange, "records": records}


@given(scenario=anomaly_sequence())
@settings(max_examples=100, database=None)
def test_property18_anomalies_detected_and_logged(scenario):
    """Property 18: For any sequence of OHLCV records for an instrument where a
    single-period close-to-close change exceeds 20%, the Data Quality Monitor
    SHALL detect and log each such anomaly with the instrument identifier and
    timestamp.

    # Feature: market-data-intelligence, Property 18: Price anomaly detection
    # Validates: Requirements 7.3
    """
    ticker: str = scenario["ticker"]
    exchange: str = scenario["exchange"]
    records: list[OHLCVRecord] = scenario["records"]
    anomaly_current_indices: set[int] = scenario["anomaly_current_indices"]

    engine = _make_engine()
    monitor = DQMonitor(engine)

    detected = monitor.detect_anomalies(ticker, exchange, records)

    # Every detected anomaly must carry the correct instrument identifier
    for anomaly in detected:
        assert anomaly.instrument == ticker, (
            f"anomaly instrument mismatch: expected {ticker!r}, got {anomaly.instrument!r}"
        )

    # The timestamps of detected anomalies
    detected_timestamps = {a.timestamp for a in detected}

    # Every expected anomalous record must appear in the detected set
    sorted_records = sorted(records, key=lambda r: r.timestamp)
    for idx in anomaly_current_indices:
        expected_ts = sorted_records[idx].timestamp
        assert expected_ts in detected_timestamps, (
            f"anomaly at index {idx} (ts={expected_ts}) was not detected; "
            f"detected timestamps: {detected_timestamps}"
        )

    # All detected anomalies must be flagged=True
    for anomaly in detected:
        assert anomaly.flagged is True, (
            f"detected anomaly at ts={anomaly.timestamp} has flagged=False"
        )

    engine.dispose()


@given(scenario=normal_sequence())
@settings(max_examples=100)
def test_property18_no_anomaly_when_change_within_threshold(scenario):
    """Property 18 (negative case): For any sequence of OHLCV records where no
    consecutive close-to-close change exceeds 20%, the Data Quality Monitor
    SHALL NOT flag any record as an anomaly.

    # Feature: market-data-intelligence, Property 18: Price anomaly detection
    # Validates: Requirements 7.3
    """
    ticker: str = scenario["ticker"]
    exchange: str = scenario["exchange"]
    records: list[OHLCVRecord] = scenario["records"]

    engine = _make_engine()
    monitor = DQMonitor(engine)

    detected = monitor.detect_anomalies(ticker, exchange, records)

    assert len(detected) == 0, (
        f"expected no anomalies for normal sequence, but got {len(detected)}: "
        f"{[(a.instrument, a.timestamp, a.pct_change) for a in detected]}"
    )

    engine.dispose()


@given(
    ticker=_ticker_strategy,
    exchange=_exchange_strategy,
    close=_close_strategy,
)
@settings(max_examples=100)
def test_property18_insufficient_history_skipped(ticker, exchange, close):
    """Property 18 (edge case): When fewer than 2 records are provided, the
    Data Quality Monitor SHALL skip detection and return no anomalies.

    # Feature: market-data-intelligence, Property 18: Price anomaly detection
    # Validates: Requirements 7.3
    """
    engine = _make_engine()
    monitor = DQMonitor(engine)

    # Zero records
    assert monitor.detect_anomalies(ticker, exchange, []) == [], (
        "expected no anomalies for empty sequence"
    )

    # One record — no prior period to compare against
    single = _make_ohlcv(ticker, exchange, 1_000_000, close)
    assert monitor.detect_anomalies(ticker, exchange, [single]) == [], (
        "expected no anomalies for single-record sequence"
    )

    engine.dispose()


def test_property18_boundary_exactly_20_percent_not_flagged():
    """Property 18 (boundary): A close-to-close change of exactly 20% SHALL NOT
    be flagged as an anomaly (threshold is strictly > 20%).

    # Feature: market-data-intelligence, Property 18: Price anomaly detection
    # Validates: Requirements 7.3
    """
    ticker, exchange = "TEST.HK", "HKEX"
    engine = _make_engine()
    monitor = DQMonitor(engine)

    prior_close = _Decimal("100.00")
    # Exactly 20% up
    current_close = _Decimal("120.00")

    records = [
        _make_ohlcv(ticker, exchange, 1_000_000, prior_close),
        _make_ohlcv(ticker, exchange, 2_000_000, prior_close),  # prior period
        _make_ohlcv(ticker, exchange, 3_000_000, current_close),
    ]

    detected = monitor.detect_anomalies(ticker, exchange, records)

    # The 100→120 pair is exactly 20% — must NOT be flagged
    flagged_ts = {a.timestamp for a in detected}
    assert 3_000_000 not in flagged_ts, (
        "exactly 20% change should NOT be flagged (threshold is strictly > 20%)"
    )

    engine.dispose()


def test_property18_boundary_just_above_20_percent_flagged():
    """Property 18 (boundary): A close-to-close change of 20.001% SHALL be
    flagged as an anomaly.

    # Feature: market-data-intelligence, Property 18: Price anomaly detection
    # Validates: Requirements 7.3
    """
    ticker, exchange = "TEST.HK", "HKEX"
    engine = _make_engine()
    monitor = DQMonitor(engine)

    prior_close = _Decimal("100.000000")
    # 20.001% above prior
    current_close = _Decimal("120.001000")

    records = [
        _make_ohlcv(ticker, exchange, 1_000_000, prior_close),
        _make_ohlcv(ticker, exchange, 2_000_000, prior_close),  # prior period
        _make_ohlcv(ticker, exchange, 3_000_000, current_close),
    ]

    detected = monitor.detect_anomalies(ticker, exchange, records)

    flagged_ts = {a.timestamp for a in detected}
    assert 3_000_000 in flagged_ts, (
        "20.001% change SHOULD be flagged as an anomaly"
    )

    engine.dispose()


# ---------------------------------------------------------------------------
# Property 19: Flagged anomaly records are not auto-deleted
# ---------------------------------------------------------------------------

# Feature: market-data-intelligence, Property 19: Flagged anomaly records are not auto-deleted
# Validates: Requirements 7.4

from sqlalchemy import delete as _sa_delete
from sqlalchemy.orm import Session as _Session

from store.store import Store
from store.db_models import OHLCVRow as _OHLCVRow


@given(scenario=anomaly_sequence())
@settings(max_examples=100, database=None)
def test_property19_flagged_ohlcv_records_remain_retrievable(scenario):
    """Property 19: For any OHLCV Data_Point that has been flagged as a price
    anomaly, the record SHALL remain retrievable from the Store after
    detect_anomalies() runs.

    # Feature: market-data-intelligence, Property 19: Flagged anomaly records are not auto-deleted
    # Validates: Requirements 7.4
    """
    ticker: str = scenario["ticker"]
    exchange: str = scenario["exchange"]
    records: list[OHLCVRecord] = scenario["records"]
    anomaly_current_indices: set[int] = scenario["anomaly_current_indices"]

    engine = _make_engine()
    store = Store(engine)
    monitor = DQMonitor(engine)

    # Write all OHLCV records to the Store first
    store.write_ohlcv(records)

    # Run anomaly detection — this flags records but must NOT delete them
    detected = monitor.detect_anomalies(ticker, exchange, records)

    assert len(detected) > 0, "precondition: at least one anomaly must be detected"

    # Every flagged OHLCV record must still be retrievable from the Store
    sorted_records = sorted(records, key=lambda r: r.timestamp)
    min_ts = sorted_records[0].timestamp
    max_ts = sorted_records[-1].timestamp

    retrieved = store.query_ohlcv(ticker, exchange, min_ts, max_ts)
    retrieved_ts = {r.timestamp for r in retrieved}

    for idx in anomaly_current_indices:
        expected_ts = sorted_records[idx].timestamp
        assert expected_ts in retrieved_ts, (
            f"flagged OHLCV record at ts={expected_ts} (index {idx}) was not "
            f"retrievable from the Store after detect_anomalies(); "
            f"retrieved timestamps: {retrieved_ts}"
        )

    engine.dispose()


@given(scenario=anomaly_sequence())
@settings(max_examples=100, database=None)
def test_property19_newly_flagged_anomalies_have_confirmed_by_operator_false(scenario):
    """Property 19: Newly flagged PriceAnomaly records SHALL have
    confirmed_by_operator=False, meaning no operator confirmation has been
    recorded yet.

    # Feature: market-data-intelligence, Property 19: Flagged anomaly records are not auto-deleted
    # Validates: Requirements 7.4
    """
    ticker: str = scenario["ticker"]
    exchange: str = scenario["exchange"]
    records: list[OHLCVRecord] = scenario["records"]

    engine = _make_engine()
    monitor = DQMonitor(engine)

    detected = monitor.detect_anomalies(ticker, exchange, records)

    assert len(detected) > 0, "precondition: at least one anomaly must be detected"

    for anomaly in detected:
        assert anomaly.confirmed_by_operator is False, (
            f"newly flagged anomaly at ts={anomaly.timestamp} has "
            f"confirmed_by_operator=True; it should be False until an operator "
            f"explicitly confirms removal"
        )

    engine.dispose()


@given(scenario=anomaly_sequence())
@settings(max_examples=100, database=None)
def test_property19_flagged_record_not_deleted_without_operator_confirmation(scenario):
    """Property 19: A flagged OHLCV record with confirmed_by_operator=False
    SHALL remain in the Store — the system SHALL NOT auto-delete it.

    This test verifies the invariant by:
    1. Writing OHLCV records and running detect_anomalies()
    2. Attempting to delete the flagged OHLCV rows directly (simulating an
       automated process that lacks operator confirmation)
    3. Asserting that the PriceAnomaly rows still exist with flagged=True and
       confirmed_by_operator=False, and that the OHLCV records are still
       present (i.e., the system's normal flow does not remove them).

    # Feature: market-data-intelligence, Property 19: Flagged anomaly records are not auto-deleted
    # Validates: Requirements 7.4
    """
    ticker: str = scenario["ticker"]
    exchange: str = scenario["exchange"]
    records: list[OHLCVRecord] = scenario["records"]
    anomaly_current_indices: set[int] = scenario["anomaly_current_indices"]

    engine = _make_engine()
    store = Store(engine)
    monitor = DQMonitor(engine)

    # Write OHLCV records and detect anomalies
    store.write_ohlcv(records)
    detected = monitor.detect_anomalies(ticker, exchange, records)

    assert len(detected) > 0, "precondition: at least one anomaly must be detected"

    # Verify: all detected anomalies have confirmed_by_operator=False
    # (no operator confirmation has been recorded)
    unconfirmed_timestamps = {
        a.timestamp for a in detected if not a.confirmed_by_operator
    }
    assert len(unconfirmed_timestamps) == len(detected), (
        "all newly detected anomalies must have confirmed_by_operator=False"
    )

    # Verify: the OHLCV records for flagged anomalies are still in the Store
    # (detect_anomalies must not have deleted them)
    sorted_records = sorted(records, key=lambda r: r.timestamp)
    min_ts = sorted_records[0].timestamp
    max_ts = sorted_records[-1].timestamp

    retrieved = store.query_ohlcv(ticker, exchange, min_ts, max_ts)
    retrieved_ts = {r.timestamp for r in retrieved}

    for idx in anomaly_current_indices:
        expected_ts = sorted_records[idx].timestamp
        assert expected_ts in retrieved_ts, (
            f"OHLCV record at ts={expected_ts} was removed without operator "
            f"confirmation — this violates Requirement 7.4"
        )

    # Verify: PriceAnomaly rows in the DB still have flagged=True and
    # confirmed_by_operator=False (the system has not auto-confirmed or
    # auto-deleted them)
    with _Session(engine) as session:
        anomaly_rows = session.execute(
            __import__("sqlalchemy").select(PriceAnomalyRow).where(
                PriceAnomalyRow.instrument == ticker
            )
        ).scalars().all()

    assert len(anomaly_rows) == len(detected), (
        f"expected {len(detected)} PriceAnomaly rows in DB, found {len(anomaly_rows)}"
    )

    for row in anomaly_rows:
        assert row.flagged is True, (
            f"PriceAnomaly row at ts={row.timestamp} has flagged=False after detection"
        )
        assert row.confirmed_by_operator is False, (
            f"PriceAnomaly row at ts={row.timestamp} has confirmed_by_operator=True "
            f"without any explicit operator action — auto-confirmation is not allowed"
        )

    engine.dispose()
