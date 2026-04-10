"""Unit tests for NewsScraper — Task 2.1.

Tests:
- test_deduplication: insert duplicate articles, assert only earliest record retained
- test_source_failure_continues: mock one source to return HTTP 500, assert remaining
  sources still fetched

Requirements: 1.3, 1.4
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import httpx
import pytest

from src.ingestion.news_scraper import (
    NewsScraper,
    _make_article_id,
    _make_headline_id,
)
from src.models.article_store import ArticleStore
from src.models.models import Article


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_article(
    ticker: str,
    url: str,
    headline: str,
    published_at: datetime,
    source: str = "Reuters",
    body_snippet: str = "",
) -> Article:
    return Article(
        id=_make_article_id(ticker, url),
        ticker=ticker,
        source=source,
        headline=headline,
        body_snippet=body_snippet,
        published_at=published_at,
        url=url,
    )


BASE_TIME = datetime(2024, 6, 1, 12, 0, 0, tzinfo=timezone.utc)


# ---------------------------------------------------------------------------
# test_deduplication
# ---------------------------------------------------------------------------

class TestDeduplication:
    """Requirement 1.3: duplicate articles are discarded; earliest record retained."""

    def test_primary_dedup_same_url_keeps_earliest(self):
        """Two articles with the same (ticker, url) → only the earliest survives."""
        store = ArticleStore(":memory:")
        scraper = NewsScraper(store)

        ticker = "1072.HK"
        url = "https://example.com/article/1"
        earlier = _make_article(ticker, url, "Headline A", BASE_TIME)
        later = _make_article(ticker, url, "Headline A", BASE_TIME + timedelta(hours=2))

        deduped = scraper._deduplicate([earlier, later])

        assert len(deduped) == 1
        assert deduped[0].published_at == BASE_TIME

    def test_primary_dedup_same_url_keeps_earliest_reversed_input_order(self):
        """Order of input should not affect which record is kept."""
        store = ArticleStore(":memory:")
        scraper = NewsScraper(store)

        ticker = "1072.HK"
        url = "https://example.com/article/2"
        earlier = _make_article(ticker, url, "Headline B", BASE_TIME)
        later = _make_article(ticker, url, "Headline B", BASE_TIME + timedelta(hours=3))

        # Pass later first
        deduped = scraper._deduplicate([later, earlier])

        assert len(deduped) == 1
        assert deduped[0].published_at == BASE_TIME

    def test_secondary_dedup_same_headline_within_24h(self):
        """Same (ticker, headline, date) within 24 h → only earliest retained."""
        store = ArticleStore(":memory:")
        scraper = NewsScraper(store)

        ticker = "601012.SH"
        headline = "LONGi reports record earnings"
        # Different URLs but same headline within 24 h
        a1 = _make_article(ticker, "https://src1.com/a", headline, BASE_TIME)
        a2 = _make_article(
            ticker, "https://src2.com/a", headline, BASE_TIME + timedelta(hours=6)
        )

        deduped = scraper._deduplicate([a1, a2])

        assert len(deduped) == 1
        assert deduped[0].published_at == BASE_TIME

    def test_secondary_dedup_same_headline_beyond_24h_kept_as_distinct(self):
        """Same headline but > 24 h apart → treated as distinct articles."""
        store = ArticleStore(":memory:")
        scraper = NewsScraper(store)

        ticker = "1072.HK"
        headline = "Dongfang Electric wins contract"
        a1 = _make_article(ticker, "https://src1.com/b", headline, BASE_TIME)
        a2 = _make_article(
            ticker, "https://src2.com/b", headline, BASE_TIME + timedelta(hours=25)
        )

        deduped = scraper._deduplicate([a1, a2])

        assert len(deduped) == 2

    def test_different_tickers_same_url_not_deduped(self):
        """Same URL but different tickers → distinct articles (different primary key)."""
        store = ArticleStore(":memory:")
        scraper = NewsScraper(store)

        url = "https://example.com/shared-article"
        a1 = _make_article("1072.HK", url, "Headline", BASE_TIME)
        a2 = _make_article("601012.SH", url, "Headline", BASE_TIME)

        deduped = scraper._deduplicate([a1, a2])

        assert len(deduped) == 2

    def test_upsert_dedup_via_store(self):
        """ArticleStore.upsert retains earliest record for same id."""
        store = ArticleStore(":memory:")
        ticker = "1072.HK"
        url = "https://example.com/article/store-test"

        earlier = _make_article(ticker, url, "Headline", BASE_TIME)
        later = _make_article(ticker, url, "Headline", BASE_TIME + timedelta(hours=1))

        store.upsert([later])
        store.upsert([earlier])  # earlier should replace later

        results = store.query(ticker, BASE_TIME - timedelta(days=1))
        assert len(results) == 1
        assert results[0].published_at.replace(tzinfo=timezone.utc) == BASE_TIME

    def test_no_duplicates_all_kept(self):
        """Distinct articles are all retained."""
        store = ArticleStore(":memory:")
        scraper = NewsScraper(store)

        articles = [
            _make_article("1072.HK", f"https://example.com/{i}", f"Headline {i}", BASE_TIME + timedelta(hours=i))
            for i in range(5)
        ]

        deduped = scraper._deduplicate(articles)
        assert len(deduped) == 5


# ---------------------------------------------------------------------------
# test_source_failure_continues
# ---------------------------------------------------------------------------

class TestSourceFailureContinues:
    """Requirement 1.4: on source failure, log and continue with remaining sources."""

    def test_http_500_source_skipped_others_fetched(self):
        """When one adapter raises HTTPStatusError, others still run."""
        store = ArticleStore(":memory:")

        # Build a scraper with mocked adapters
        scraper = NewsScraper(store, tickers=["1072.HK"])

        good_article = _make_article(
            "1072.HK",
            "https://good-source.com/article",
            "Good headline",
            BASE_TIME,
            source="Caixin",
        )

        # Adapter that raises HTTP 500
        failing_adapter = MagicMock()
        failing_adapter.source_name = "Reuters"
        mock_response = MagicMock()
        mock_response.status_code = 500
        failing_adapter.fetch.side_effect = httpx.HTTPStatusError(
            "500 Server Error", request=MagicMock(), response=mock_response
        )

        # Adapter that succeeds
        succeeding_adapter = MagicMock()
        succeeding_adapter.source_name = "Caixin"
        succeeding_adapter.fetch.return_value = [good_article]

        # Stub adapters that return nothing
        stub_adapter_1 = MagicMock()
        stub_adapter_1.source_name = "Bloomberg"
        stub_adapter_1.fetch.return_value = []

        stub_adapter_2 = MagicMock()
        stub_adapter_2.source_name = "财联社"
        stub_adapter_2.fetch.return_value = []

        scraper._adapters = [
            failing_adapter,
            succeeding_adapter,
            stub_adapter_1,
            stub_adapter_2,
        ]

        articles = scraper.fetch("1072.HK", lookback_days=180)

        # Failing adapter was called
        failing_adapter.fetch.assert_called_once()
        # Succeeding adapter was also called (scraper continued)
        succeeding_adapter.fetch.assert_called_once()
        # The good article was returned
        assert len(articles) == 1
        assert articles[0].source == "Caixin"

    def test_request_error_source_skipped_others_fetched(self):
        """When one adapter raises RequestError (network failure), others still run."""
        store = ArticleStore(":memory:")
        scraper = NewsScraper(store, tickers=["601012.SH"])

        good_article = _make_article(
            "601012.SH",
            "https://cls.cn/article/1",
            "LONGi news",
            BASE_TIME,
            source="财联社",
        )

        network_failing = MagicMock()
        network_failing.source_name = "Bloomberg"
        network_failing.fetch.side_effect = httpx.ConnectError("Connection refused")

        cls_adapter = MagicMock()
        cls_adapter.source_name = "财联社"
        cls_adapter.fetch.return_value = [good_article]

        stub1 = MagicMock()
        stub1.source_name = "Reuters"
        stub1.fetch.return_value = []

        stub2 = MagicMock()
        stub2.source_name = "Caixin"
        stub2.fetch.return_value = []

        scraper._adapters = [network_failing, cls_adapter, stub1, stub2]

        articles = scraper.fetch("601012.SH", lookback_days=180)

        network_failing.fetch.assert_called_once()
        cls_adapter.fetch.assert_called_once()
        assert len(articles) == 1
        assert articles[0].source == "财联社"

    def test_all_sources_fail_returns_empty(self):
        """When all adapters fail, fetch returns empty list (no exception raised)."""
        store = ArticleStore(":memory:")
        scraper = NewsScraper(store, tickers=["1072.HK"])

        for i, name in enumerate(["Reuters", "Bloomberg", "Caixin", "财联社"]):
            adapter = MagicMock()
            adapter.source_name = name
            mock_resp = MagicMock()
            mock_resp.status_code = 503
            adapter.fetch.side_effect = httpx.HTTPStatusError(
                "503", request=MagicMock(), response=mock_resp
            )

        failing_adapters = []
        for name in ["Reuters", "Bloomberg", "Caixin", "财联社"]:
            adapter = MagicMock()
            adapter.source_name = name
            mock_resp = MagicMock()
            mock_resp.status_code = 503
            adapter.fetch.side_effect = httpx.HTTPStatusError(
                "503", request=MagicMock(), response=mock_resp
            )
            failing_adapters.append(adapter)

        scraper._adapters = failing_adapters

        # Should not raise — returns empty list
        articles = scraper.fetch("1072.HK", lookback_days=180)
        assert articles == []

    def test_run_all_persists_to_store(self):
        """run_all() fetches articles and persists them via ArticleStore.upsert."""
        store = ArticleStore(":memory:")
        scraper = NewsScraper(store, tickers=["1072.HK"])

        article = _make_article(
            "1072.HK",
            "https://reuters.com/article/dongfang",
            "Dongfang wins UHV contract",
            BASE_TIME,
            source="Reuters",
        )

        mock_adapter = MagicMock()
        mock_adapter.source_name = "Reuters"
        mock_adapter.fetch.return_value = [article]

        stub_adapters = []
        for name in ["Bloomberg", "Caixin", "财联社"]:
            stub = MagicMock()
            stub.source_name = name
            stub.fetch.return_value = []
            stub_adapters.append(stub)

        scraper._adapters = [mock_adapter] + stub_adapters

        result = scraper.run_all()

        assert result.inserted == 1
        assert len(result.articles) == 1

        stored = store.query("1072.HK", BASE_TIME - timedelta(days=1))
        assert len(stored) == 1
        assert stored[0].headline == "Dongfang wins UHV contract"
