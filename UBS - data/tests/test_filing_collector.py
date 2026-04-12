"""Tests for HKEXFilingCollector."""

from __future__ import annotations

import logging
from unittest.mock import MagicMock, call, patch

import pytest

from collector.client import CollectorFetchError
from collector.filing_collector import HKEXFilingCollector
from models import CollectorError, FilingRecord

FILING_DICT = {
    "filing_id": "f1",
    "source_url": "https://example.com/filing/1",
    "publication_ts": 1700000000000,
    "stock_code": "0700",
    "filing_type": "annual_report",
    "title": "Annual Report 2023",
    "full_text": "Full text here.",
}

FILING_RECORD = FilingRecord(
    filing_id="f1",
    source_url="https://example.com/filing/1",
    publication_ts=1700000000000,
    stock_code="0700",
    filing_type="annual_report",
    title="Annual Report 2023",
    full_text="Full text here.",
    raw_payload_ref="/raw/filings/job1_0700.json",
)


def _make_collector(fetch_return=None, write_return=1):
    client = MagicMock()
    client.fetch.return_value = fetch_return or {"filings": [FILING_DICT]}

    raw_store = MagicMock()
    raw_store.put.return_value = "/raw/filings/job1_0700.json"

    normaliser = MagicMock()
    normaliser.normalise_filing.return_value = FILING_RECORD

    store = MagicMock()
    store.write_filing.return_value = write_return

    return HKEXFilingCollector(client, raw_store, normaliser, store), client, raw_store, normaliser, store


def test_collect_inserts_new_filings():
    collector, client, raw_store, normaliser, store = _make_collector(write_return=1)

    results = collector.collect(["0700"], job_id="job1")

    assert results == [FILING_RECORD]
    client.fetch.assert_called_once_with(
        "https://www1.hkexnews.hk/search/titlesearch.xhtml",
        params={"stockCode": "0700"},
    )
    raw_store.put.assert_called_once()
    normaliser.normalise_filing.assert_called_once_with(FILING_DICT, raw_payload_ref="/raw/filings/job1_0700.json")
    store.write_filing.assert_called_once_with([FILING_RECORD])


def test_collect_logs_dedup_on_duplicate(caplog):
    collector, _, _, _, _ = _make_collector(write_return=0)

    with caplog.at_level(logging.INFO, logger="collector"):
        results = collector.collect(["0700"], job_id="job1")

    assert results == []
    assert any("DEDUP filing" in r.message for r in caplog.records)
    assert any("https://example.com/filing/1" in r.message for r in caplog.records)


def test_collect_warns_and_continues_on_fetch_error(caplog):
    collector, client, _, _, _ = _make_collector()
    error = CollectorError(source="hkex", timestamp="2024-01-01T00:00:00Z", raw_payload="", reason="timeout", retries=3)
    client.fetch.side_effect = CollectorFetchError(error)

    with caplog.at_level(logging.WARNING, logger="collector"):
        results = collector.collect(["0700", "0005"], job_id="job1")

    assert results == []
    assert client.fetch.call_count == 2


def test_sweep_calls_collect_with_lookback():
    collector, client, raw_store, _, store = _make_collector(write_return=1)

    with patch("collector.filing_collector.date") as mock_date:
        mock_date.today.return_value.__class__ = type("date", (), {"isoformat": lambda self: "2024-01-15"})
        mock_date.today.return_value.isoformat.return_value = "2024-01-15"

        results = collector.sweep(["0700"], lookback_days=7)

    client.fetch.assert_called_once_with(
        "https://www1.hkexnews.hk/search/titlesearch.xhtml",
        params={"stockCode": "0700", "lookbackDays": 7},
    )
    assert results == [FILING_RECORD]
