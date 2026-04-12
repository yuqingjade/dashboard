"""Property-based tests for Collector retry and failure logging.

# Feature: market-data-intelligence, Property 2: Collector retry and failure logging
# Validates: Requirements 1.3
"""

from __future__ import annotations

import json
import logging
from typing import Any
from unittest.mock import MagicMock, call, patch

import httpx
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from collector.client import CollectorClient, CollectorFetchError

# ---------------------------------------------------------------------------
# Strategies for generating malformed / incomplete OHLCV payloads
# ---------------------------------------------------------------------------

_OHLCV_FIELDS = ["open", "high", "low", "close", "volume", "timestamp", "ticker", "bar_type"]

# Strategy: dict with some required OHLCV fields missing
missing_field_payload = st.fixed_dictionaries(
    {},
    optional={
        "open": st.floats(min_value=0.01, max_value=9999.0, allow_nan=False, allow_infinity=False),
        "high": st.floats(min_value=0.01, max_value=9999.0, allow_nan=False, allow_infinity=False),
        "low": st.floats(min_value=0.01, max_value=9999.0, allow_nan=False, allow_infinity=False),
        "close": st.floats(min_value=0.01, max_value=9999.0, allow_nan=False, allow_infinity=False),
        "volume": st.integers(min_value=0, max_value=10_000_000),
        "timestamp": st.integers(min_value=1, max_value=9_999_999_999_999),
        "ticker": st.text(min_size=0, max_size=5),
    },
).filter(lambda d: len(d) < len(_OHLCV_FIELDS))  # at least one field missing

# Strategy: dict with wrong types for OHLCV fields
wrong_type_payload = st.fixed_dictionaries({
    "open": st.text(min_size=1, max_size=10),   # string instead of number
    "high": st.none(),
    "low": st.booleans(),
    "close": st.lists(st.integers(), min_size=0, max_size=3),
    "volume": st.text(min_size=1, max_size=5),
    "timestamp": st.none(),
    "ticker": st.integers(),
    "bar_type": st.integers(),
})

# Strategy: empty response
empty_payload = st.just({})

# Strategy: non-dict responses serialised as strings (simulates garbled JSON)
garbled_payload = st.one_of(
    st.just(""),
    st.just("null"),
    st.just("[]"),
    st.text(min_size=0, max_size=50),
)

# Combined strategy: any malformed payload (as a string, simulating raw HTTP body)
malformed_payload_strategy = st.one_of(
    missing_field_payload.map(json.dumps),
    wrong_type_payload.map(json.dumps),
    empty_payload.map(json.dumps),
    garbled_payload,
)

# Strategy for source names
source_strategy = st.text(
    alphabet=st.characters(whitelist_categories=("Lu", "Ll", "Nd"), whitelist_characters="_-"),
    min_size=1,
    max_size=32,
)

# Strategy for HTTP error status codes (non-auth, non-2xx)
error_status_strategy = st.sampled_from([400, 404, 422, 429, 500, 502, 503, 504])


# ---------------------------------------------------------------------------
# Helper: build a mock httpx.Response
# ---------------------------------------------------------------------------

def _make_response(status_code: int, text: str = "") -> MagicMock:
    response = MagicMock(spec=httpx.Response)
    response.status_code = status_code
    response.text = text
    response.is_success = 200 <= status_code < 300
    return response


# ---------------------------------------------------------------------------
# Property 2: Collector retry and failure logging
# ---------------------------------------------------------------------------

@given(
    source=source_strategy,
    raw_payload=malformed_payload_strategy,
    status_code=error_status_strategy,
)
@settings(max_examples=100)
def test_property2_collector_retries_exactly_3_times(source, raw_payload, status_code):
    """Property 2: For any malformed/incomplete OHLCV response, the Collector
    SHALL attempt the request exactly 3 times (not more, not fewer).

    # Feature: market-data-intelligence, Property 2: Collector retry and failure logging
    # Validates: Requirements 1.3
    """
    client = CollectorClient(source=source)
    mock_response = _make_response(status_code, text=raw_payload)

    with patch("httpx.Client") as mock_client_cls:
        mock_ctx = MagicMock()
        mock_client_cls.return_value.__enter__ = MagicMock(return_value=mock_ctx)
        mock_client_cls.return_value.__exit__ = MagicMock(return_value=False)
        mock_ctx.get.return_value = mock_response

        with patch("time.sleep"):
            with pytest.raises(CollectorFetchError):
                client.fetch("http://mock-source.example.com/ohlcv")

    # Exactly 3 attempts (max_attempts = len(_RETRY_DELAYS) = 3)
    assert mock_ctx.get.call_count == 3, (
        f"Expected exactly 3 attempts, got {mock_ctx.get.call_count}"
    )


@given(
    source=source_strategy,
    raw_payload=malformed_payload_strategy,
    status_code=error_status_strategy,
)
@settings(max_examples=100)
def test_property2_each_failure_logs_collector_error_with_required_fields(
    source, raw_payload, status_code
):
    """Property 2: Each failure attempt SHALL log a CollectorError containing
    source name, timestamp, and raw_payload.

    # Feature: market-data-intelligence, Property 2: Collector retry and failure logging
    # Validates: Requirements 1.3
    """
    client = CollectorClient(source=source)
    mock_response = _make_response(status_code, text=raw_payload)

    log_records: list[logging.LogRecord] = []

    class CapturingHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            log_records.append(record)

    handler = CapturingHandler()
    collector_logger = logging.getLogger("collector")
    collector_logger.addHandler(handler)
    collector_logger.setLevel(logging.DEBUG)

    try:
        with patch("httpx.Client") as mock_client_cls:
            mock_ctx = MagicMock()
            mock_client_cls.return_value.__enter__ = MagicMock(return_value=mock_ctx)
            mock_client_cls.return_value.__exit__ = MagicMock(return_value=False)
            mock_ctx.get.return_value = mock_response

            with patch("time.sleep"):
                with pytest.raises(CollectorFetchError):
                    client.fetch("http://mock-source.example.com/ohlcv")
    finally:
        collector_logger.removeHandler(handler)

    # There should be at least one FETCH_ERROR log entry per attempt (3 total)
    fetch_error_logs = [r for r in log_records if "FETCH_ERROR" in r.getMessage()]
    assert len(fetch_error_logs) == 3, (
        f"Expected 3 FETCH_ERROR log entries (one per attempt), got {len(fetch_error_logs)}"
    )

    # Each log entry must contain source name, timestamp, and reason (raw_payload is in CollectorError)
    for record in fetch_error_logs:
        msg = record.getMessage()
        assert source in msg, f"Log entry missing source name '{source}': {msg}"
        assert "ts=" in msg, f"Log entry missing timestamp field: {msg}"
        assert "reason=" in msg, f"Log entry missing reason field: {msg}"


@given(
    source=source_strategy,
    raw_payload=malformed_payload_strategy,
    status_code=error_status_strategy,
)
@settings(max_examples=100)
def test_property2_record_marked_failed_after_all_retries_exhausted(
    source, raw_payload, status_code
):
    """Property 2: After all retries are exhausted, the record SHALL be marked
    as failed (CollectorFetchError raised with a populated CollectorError).

    # Feature: market-data-intelligence, Property 2: Collector retry and failure logging
    # Validates: Requirements 1.3
    """
    client = CollectorClient(source=source)
    mock_response = _make_response(status_code, text=raw_payload)

    with patch("httpx.Client") as mock_client_cls:
        mock_ctx = MagicMock()
        mock_client_cls.return_value.__enter__ = MagicMock(return_value=mock_ctx)
        mock_client_cls.return_value.__exit__ = MagicMock(return_value=False)
        mock_ctx.get.return_value = mock_response

        with patch("time.sleep"):
            with pytest.raises(CollectorFetchError) as exc_info:
                client.fetch("http://mock-source.example.com/ohlcv")

    error = exc_info.value.error
    # The CollectorError must carry the source name
    assert error.source == source, (
        f"CollectorError.source expected '{source}', got '{error.source}'"
    )
    # The CollectorError must carry a non-empty timestamp (ISO8601)
    assert error.timestamp, "CollectorError.timestamp must be non-empty"
    # The CollectorError must carry the raw payload
    assert error.raw_payload == raw_payload, (
        f"CollectorError.raw_payload mismatch: expected {raw_payload!r}, got {error.raw_payload!r}"
    )
    # retries field must be > 0 (record was attempted)
    assert error.retries > 0, f"CollectorError.retries should be > 0, got {error.retries}"


@given(
    source=source_strategy,
    raw_payload=malformed_payload_strategy,
    status_code=error_status_strategy,
)
@settings(max_examples=100)
def test_property2_exponential_backoff_delays_are_correct(source, raw_payload, status_code):
    """Property 2: The exponential back-off delays between attempts SHALL be
    1s (between attempt 1→2) and 2s (between attempt 2→3).

    # Feature: market-data-intelligence, Property 2: Collector retry and failure logging
    # Validates: Requirements 1.3
    """
    client = CollectorClient(source=source)
    mock_response = _make_response(status_code, text=raw_payload)

    with patch("httpx.Client") as mock_client_cls:
        mock_ctx = MagicMock()
        mock_client_cls.return_value.__enter__ = MagicMock(return_value=mock_ctx)
        mock_client_cls.return_value.__exit__ = MagicMock(return_value=False)
        mock_ctx.get.return_value = mock_response

        with patch("time.sleep") as mock_sleep:
            with pytest.raises(CollectorFetchError):
                client.fetch("http://mock-source.example.com/ohlcv")

    # With 3 total attempts, sleep is called between attempt 1→2 and 2→3 (not after the last)
    sleep_calls = mock_sleep.call_args_list
    assert len(sleep_calls) == 2, (
        f"Expected 2 sleep calls (between 3 attempts), got {len(sleep_calls)}: {sleep_calls}"
    )
    assert sleep_calls[0] == call(1), (
        f"First sleep should be 1s, got {sleep_calls[0]}"
    )
    assert sleep_calls[1] == call(2), (
        f"Second sleep should be 2s, got {sleep_calls[1]}"
    )


@given(
    source=source_strategy,
    raw_payload=malformed_payload_strategy,
)
@settings(max_examples=100)
def test_property2_network_error_retries_exactly_3_times(source, raw_payload):
    """Property 2: For network-level errors (httpx.RequestError), the Collector
    SHALL also attempt exactly 3 times and mark the record as failed.

    # Feature: market-data-intelligence, Property 2: Collector retry and failure logging
    # Validates: Requirements 1.3
    """
    client = CollectorClient(source=source)

    with patch("httpx.Client") as mock_client_cls:
        mock_ctx = MagicMock()
        mock_client_cls.return_value.__enter__ = MagicMock(return_value=mock_ctx)
        mock_client_cls.return_value.__exit__ = MagicMock(return_value=False)
        mock_ctx.get.side_effect = httpx.RequestError(raw_payload)

        with patch("time.sleep"):
            with pytest.raises(CollectorFetchError) as exc_info:
                client.fetch("http://mock-source.example.com/ohlcv")

    assert mock_ctx.get.call_count == 3, (
        f"Expected exactly 3 attempts on network error, got {mock_ctx.get.call_count}"
    )
    error = exc_info.value.error
    assert error.source == source
    assert error.raw_payload == raw_payload
