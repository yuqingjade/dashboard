"""Tests for HKEXMarketCollector and SSEMarketCollector."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from collector.client import CollectorAuthError, CollectorFetchError
from collector.market_collectors import HKEXMarketCollector, SSEMarketCollector
from models import CollectorError, OHLCVRecord
from normaliser.normaliser import Normaliser
from store.raw_payload_store import RawPayloadStore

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


def _make_collector_error() -> CollectorError:
    return CollectorError(
        source="test", timestamp="2024-01-01T00:00:00Z", raw_payload="", reason="err", retries=3
    )


def _make_hkex(client, raw_store=None, normaliser=None):
    raw_store = raw_store or MagicMock(spec=RawPayloadStore)
    normaliser = normaliser or Normaliser()
    return HKEXMarketCollector(client=client, raw_store=raw_store, normaliser=normaliser)


def _make_sse(client, raw_store=None, normaliser=None):
    raw_store = raw_store or MagicMock(spec=RawPayloadStore)
    normaliser = normaliser or Normaliser()
    return SSEMarketCollector(client=client, raw_store=raw_store, normaliser=normaliser)


def test_hkex_collect_returns_records():
    client = MagicMock()
    client.fetch.return_value = VALID_OHLCV
    collector = _make_hkex(client)

    records = collector.collect(["0700.HK"], job_id="job1")

    assert len(records) == 1
    assert isinstance(records[0], OHLCVRecord)
    assert records[0].ticker == "0700.HK"
    assert records[0].exchange == "HKEX"


def test_hkex_collect_skips_on_fetch_error():
    client = MagicMock()
    client.fetch.side_effect = CollectorFetchError(_make_collector_error())
    collector = _make_hkex(client)

    records = collector.collect(["0700.HK"], job_id="job1")

    assert records == []


def test_hkex_collect_reraises_auth_error():
    client = MagicMock()
    client.fetch.side_effect = CollectorAuthError(_make_collector_error())
    collector = _make_hkex(client)

    with pytest.raises(CollectorAuthError):
        collector.collect(["0700.HK"], job_id="job1")


def test_sse_collect_attaches_sse_exchange():
    sse_ticker = {**VALID_OHLCV, "ticker": "600519.SS"}
    client = MagicMock()
    client.fetch.return_value = sse_ticker
    collector = _make_sse(client)

    records = collector.collect(["600519.SS"], job_id="job2")

    assert len(records) == 1
    assert records[0].exchange == "SSE"
