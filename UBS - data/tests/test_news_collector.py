"""Tests for NewsCollector."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, call

import pytest

from collector.client import CollectorAuthError, CollectorFetchError
from collector.news_collector import NewsCollector, NewsSourceConfig
from models import CollectorError, NewsRecord

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_ARTICLE = {
    "article_id": "a1",
    "source_name": "bloomberg",
    "headline": "Markets rally",
    "publication_ts": 1_700_000_000_000,
    "author": "Jane Doe",
    "body_text": "Stocks rose sharply today.",
    "ticker_tags": ["AAPL", "MSFT"],
}

_ARTICLE_2 = {**_ARTICLE, "article_id": "a2", "source_name": "reuters"}
_ARTICLE_3 = {**_ARTICLE, "article_id": "a3", "source_name": "ft"}

_SOURCES = [
    NewsSourceConfig(name="bloomberg", base_url="https://bloomberg.example/api", max_lookback_days=90),
    NewsSourceConfig(name="reuters", base_url="https://reuters.example/api", max_lookback_days=60),
    NewsSourceConfig(name="ft", base_url="https://ft.example/api", max_lookback_days=30),
]


def _make_record(article: dict) -> NewsRecord:
    return NewsRecord(**{k: article[k] for k in NewsRecord.model_fields if k in article})


def _build_collector(client, raw_store=None, normaliser=None, store=None):
    if raw_store is None:
        raw_store = MagicMock()
        raw_store.put.return_value = "/tmp/ref.json"
    if normaliser is None:
        normaliser = MagicMock()
    if store is None:
        store = MagicMock()
        store.write_news.return_value = 1
    return NewsCollector(
        client=client,
        raw_store=raw_store,
        normaliser=normaliser,
        store=store,
        sources=_SOURCES,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_collect_returns_articles_from_all_sources():
    client = MagicMock()
    client.fetch.side_effect = [
        {"articles": [_ARTICLE]},
        {"articles": [_ARTICLE_2]},
        {"articles": [_ARTICLE_3]},
    ]

    record1 = _make_record(_ARTICLE)
    record2 = _make_record(_ARTICLE_2)
    record3 = _make_record(_ARTICLE_3)

    normaliser = MagicMock()
    normaliser.normalise_news.side_effect = [record1, record2, record3]

    store = MagicMock()
    store.write_news.return_value = 1

    collector = _build_collector(client, normaliser=normaliser, store=store)
    results = collector.collect(["AAPL"], "job1")

    assert len(results) == 3
    assert client.fetch.call_count == 3
    # Each source fetched with correct base_url and query param
    for src in _SOURCES:
        client.fetch.assert_any_call(src.base_url, params={"q": "AAPL"})


def test_collect_skips_source_on_auth_error():
    err = CollectorError(source="bloomberg", timestamp="2024-01-01T00:00:00Z",
                         raw_payload="", reason="HTTP 401", retries=0)
    client = MagicMock()
    client.fetch.side_effect = [
        CollectorAuthError(err),
        {"articles": [_ARTICLE_2]},
        {"articles": [_ARTICLE_3]},
    ]

    record2 = _make_record(_ARTICLE_2)
    record3 = _make_record(_ARTICLE_3)

    normaliser = MagicMock()
    normaliser.normalise_news.side_effect = [record2, record3]

    store = MagicMock()
    store.write_news.return_value = 1

    collector = _build_collector(client, normaliser=normaliser, store=store)
    results = collector.collect(["AAPL"], "job1")

    # bloomberg skipped, reuters + ft returned
    assert len(results) == 2
    assert client.fetch.call_count == 3  # still attempted all sources


def test_collect_skips_source_on_fetch_error():
    err = CollectorError(source="reuters", timestamp="2024-01-01T00:00:00Z",
                         raw_payload="", reason="timeout", retries=3)
    client = MagicMock()
    client.fetch.side_effect = [
        {"articles": [_ARTICLE]},
        CollectorFetchError(err),
        {"articles": [_ARTICLE_3]},
    ]

    record1 = _make_record(_ARTICLE)
    record3 = _make_record(_ARTICLE_3)

    normaliser = MagicMock()
    normaliser.normalise_news.side_effect = [record1, record3]

    store = MagicMock()
    store.write_news.return_value = 1

    collector = _build_collector(client, normaliser=normaliser, store=store)
    results = collector.collect(["AAPL"], "job1")

    assert len(results) == 2
    assert client.fetch.call_count == 3


def test_backfill_passes_lookback_param():
    client = MagicMock()
    client.fetch.side_effect = [
        {"articles": [_ARTICLE]},
        {"articles": [_ARTICLE_2]},
        {"articles": [_ARTICLE_3]},
    ]

    normaliser = MagicMock()
    normaliser.normalise_news.side_effect = [
        _make_record(_ARTICLE),
        _make_record(_ARTICLE_2),
        _make_record(_ARTICLE_3),
    ]

    store = MagicMock()
    store.write_news.return_value = 1

    collector = _build_collector(client, normaliser=normaliser, store=store)
    collector.backfill(["MSFT"], "job2")

    # Each source should have lookbackDays matching its config
    expected_calls = [
        call("https://bloomberg.example/api", params={"q": "MSFT", "lookbackDays": 90}),
        call("https://reuters.example/api",   params={"q": "MSFT", "lookbackDays": 60}),
        call("https://ft.example/api",        params={"q": "MSFT", "lookbackDays": 30}),
    ]
    client.fetch.assert_has_calls(expected_calls, any_order=False)
