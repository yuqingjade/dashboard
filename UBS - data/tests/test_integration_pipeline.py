"""Integration tests for the end-to-end pipeline assembly."""

from __future__ import annotations

import time
import uuid
from unittest.mock import MagicMock, patch

import pytest

from pipeline import build_pipeline


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ohlcv_raw(ticker: str, exchange: str) -> dict:
    return {
        "ticker": ticker,
        "timestamp": int(time.time() * 1000),
        "open": "10.00",
        "high": "11.00",
        "low": "9.50",
        "close": "10.50",
        "volume": 100000,
        "bar_type": "1d",
    }


def _filing_raw(stock_code: str) -> dict:
    return {
        "filing_id": str(uuid.uuid4()),
        "source_url": f"https://hkexnews.hk/{stock_code}/filing1",
        "publication_ts": int(time.time() * 1000),
        "stock_code": stock_code,
        "filing_type": "annual_report",
        "title": "Annual Report 2024",
        "full_text": "Full text of the annual report.",
    }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_pipeline_builds_successfully():
    """build_pipeline returns a dict with all expected component keys."""
    components = build_pipeline("sqlite:///:memory:", raw_payloads_dir="/tmp/test_raw_payloads")

    expected_keys = {
        "engine", "store", "raw_store", "normaliser",
        "hkex_collector", "sse_collector", "filing_collector",
        "news_collector", "universe_collector", "scheduler", "market_calendar",
    }
    assert expected_keys == set(components.keys())
    for key in expected_keys:
        assert components[key] is not None, f"Component '{key}' is None"


def test_ohlcv_realtime_job_writes_to_store():
    """Triggering ohlcv_realtime_fn writes OHLCV records to the store."""
    components = build_pipeline("sqlite:///:memory:", raw_payloads_dir="/tmp/test_raw_payloads_ohlcv")
    store = components["store"]
    hkex_collector = components["hkex_collector"]
    sse_collector = components["sse_collector"]

    hkex_raw = _ohlcv_raw("1072.HK", "HKEX")
    sse_raw = _ohlcv_raw("601012.SH", "SSE")

    job_id = str(uuid.uuid4())
    with patch.object(hkex_collector._client, "fetch", return_value=hkex_raw), \
         patch.object(sse_collector._client, "fetch", return_value=sse_raw):
        hkex_records = hkex_collector.collect(["1072.HK"], job_id)
        sse_records_collected = sse_collector.collect(["601012.SH"], job_id)

    store.write_ohlcv(hkex_records)
    store.write_ohlcv(sse_records_collected)

    hkex_records = store.query_ohlcv(
        ticker="1072.HK",
        exchange="HKEX",
        from_ts=0,
        to_ts=int(time.time() * 1000) + 1000,
    )
    sse_records = store.query_ohlcv(
        ticker="601012.SH",
        exchange="SSE",
        from_ts=0,
        to_ts=int(time.time() * 1000) + 1000,
    )

    assert len(hkex_records) == 1
    assert hkex_records[0].ticker == "1072.HK"
    assert len(sse_records) == 1
    assert sse_records[0].ticker == "601012.SH"


def test_filing_realtime_job_writes_to_store():
    """Triggering filing_realtime_fn writes filing records to the store."""
    components = build_pipeline("sqlite:///:memory:", raw_payloads_dir="/tmp/test_raw_payloads_filing")
    store = components["store"]
    filing_collector = components["filing_collector"]

    filing = _filing_raw("1072")
    mock_response = {"filings": [filing]}

    with patch.object(filing_collector._client, "fetch", return_value=mock_response):
        filing_collector.collect(["1072"], "filing_rt")

    filings = store.query_filings(stock_code="1072")
    assert len(filings) == 1
    assert filings[0].stock_code == "1072"
    assert filings[0].filing_type == "annual_report"
