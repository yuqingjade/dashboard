"""Property-based tests for news authentication error handling.

# Feature: market-data-intelligence, Property 12: News authentication error handling
# Validates: Requirements 5.4
"""

from __future__ import annotations

import logging
from unittest.mock import MagicMock, patch

import httpx
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from collector.client import CollectorAuthError, CollectorClient

# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------

# Strategy for arbitrary news source names
news_source_strategy = st.text(
    alphabet=st.characters(whitelist_categories=("Lu", "Ll", "Nd"), whitelist_characters="_-"),
    min_size=1,
    max_size=64,
)

# Strategy for HTTP authentication error status codes (401 and 403 only)
auth_status_strategy = st.sampled_from([401, 403])


# ---------------------------------------------------------------------------
# Helper: build a mock httpx.Response
# ---------------------------------------------------------------------------

def _make_response(status_code: int, text: str = "unauthorized") -> MagicMock:
    response = MagicMock(spec=httpx.Response)
    response.status_code = status_code
    response.text = text
    response.is_success = False
    return response


# ---------------------------------------------------------------------------
# Property 12: News authentication error handling
# ---------------------------------------------------------------------------

@given(
    source=news_source_strategy,
    status_code=auth_status_strategy,
)
@settings(max_examples=100)
def test_property12_zero_retry_attempts_on_auth_error(source, status_code):
    """Property 12: For any authentication error (HTTP 401/403) from any news
    source API, the Collector SHALL make zero retry attempts.

    # Feature: market-data-intelligence, Property 12: News authentication error handling
    # Validates: Requirements 5.4
    """
    client = CollectorClient(source=source)
    mock_response = _make_response(status_code)

    with patch("httpx.Client") as mock_client_cls:
        mock_ctx = MagicMock()
        mock_client_cls.return_value.__enter__ = MagicMock(return_value=mock_ctx)
        mock_client_cls.return_value.__exit__ = MagicMock(return_value=False)
        mock_ctx.get.return_value = mock_response

        with patch("time.sleep") as mock_sleep:
            with pytest.raises(CollectorAuthError):
                client.fetch("http://mock-news-source.example.com/articles")

    # Zero retry attempts: the HTTP client is called exactly once
    assert mock_ctx.get.call_count == 1, (
        f"Expected exactly 1 attempt (zero retries) on auth error, "
        f"got {mock_ctx.get.call_count}"
    )
    # No sleep between retries (because there are none)
    mock_sleep.assert_not_called()


@given(
    source=news_source_strategy,
    status_code=auth_status_strategy,
)
@settings(max_examples=100)
def test_property12_log_entry_contains_source_name_and_timestamp(source, status_code):
    """Property 12: For any authentication error (HTTP 401/403) from any news
    source API, the Collector SHALL log an entry containing the source name
    and timestamp.

    # Feature: market-data-intelligence, Property 12: News authentication error handling
    # Validates: Requirements 5.4
    """
    client = CollectorClient(source=source)
    mock_response = _make_response(status_code)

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
                with pytest.raises(CollectorAuthError):
                    client.fetch("http://mock-news-source.example.com/articles")
    finally:
        collector_logger.removeHandler(handler)

    # There must be at least one AUTH_ERROR log entry
    auth_error_logs = [r for r in log_records if "AUTH_ERROR" in r.getMessage()]
    assert len(auth_error_logs) >= 1, (
        f"Expected at least one AUTH_ERROR log entry, got {len(auth_error_logs)}. "
        f"All log messages: {[r.getMessage() for r in log_records]}"
    )

    # The log entry must contain the source name
    for record in auth_error_logs:
        msg = record.getMessage()
        assert source in msg, (
            f"AUTH_ERROR log entry missing source name '{source}': {msg}"
        )
        # The log entry must contain a timestamp field
        assert "ts=" in msg, (
            f"AUTH_ERROR log entry missing timestamp field: {msg}"
        )


@given(
    source=news_source_strategy,
    status_code=auth_status_strategy,
)
@settings(max_examples=100)
def test_property12_operator_alert_raised_via_collector_auth_error(source, status_code):
    """Property 12: For any authentication error (HTTP 401/403) from any news
    source API, the Collector SHALL raise an operator alert (CollectorAuthError
    with a populated CollectorError carrying source, timestamp, and retries=0).

    # Feature: market-data-intelligence, Property 12: News authentication error handling
    # Validates: Requirements 5.4
    """
    client = CollectorClient(source=source)
    mock_response = _make_response(status_code)

    with patch("httpx.Client") as mock_client_cls:
        mock_ctx = MagicMock()
        mock_client_cls.return_value.__enter__ = MagicMock(return_value=mock_ctx)
        mock_client_cls.return_value.__exit__ = MagicMock(return_value=False)
        mock_ctx.get.return_value = mock_response

        with patch("time.sleep"):
            with pytest.raises(CollectorAuthError) as exc_info:
                client.fetch("http://mock-news-source.example.com/articles")

    error = exc_info.value.error

    # The operator alert (CollectorAuthError) must carry the source name
    assert error.source == source, (
        f"CollectorAuthError.error.source expected '{source}', got '{error.source}'"
    )
    # The operator alert must carry a non-empty ISO8601 timestamp
    assert error.timestamp, "CollectorAuthError.error.timestamp must be non-empty"
    # The operator alert must record zero retries
    assert error.retries == 0, (
        f"CollectorAuthError.error.retries must be 0 (no retries on auth error), "
        f"got {error.retries}"
    )
    # The HTTP status code must be reflected in the reason
    assert str(status_code) in error.reason, (
        f"CollectorAuthError.error.reason should contain status code {status_code}, "
        f"got '{error.reason}'"
    )
