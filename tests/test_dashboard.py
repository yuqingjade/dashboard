"""Integration tests for Dashboard composition and refresh pipeline.

Task 11.1 — End-to-end smoke tests with mocked data sources.

Requirements: 6.4, 6.5
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.dashboard import Dashboard, ModuleResult, RefreshResult
from src.models.models import Article


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_article(ticker: str, idx: int, theme: str = "Policy") -> Article:
    url = f"https://example.com/{ticker}/{idx}"
    article_id = hashlib.sha256(f"{ticker}|{url}".encode()).hexdigest()
    return Article(
        id=article_id,
        ticker=ticker,
        source="Reuters",
        headline=f"Test headline {idx} for {ticker}",
        body_snippet=f"Body snippet {idx}",
        published_at=datetime.now(timezone.utc) - timedelta(days=idx),
        url=url,
        theme=theme,
        sentiment_score=0.1 * (idx % 10 - 5),
    )


def _make_price_df(ticker: str, n: int = 30) -> pd.DataFrame:
    base = datetime(2024, 1, 1)
    rows = []
    for i in range(n):
        rows.append(
            {
                "date": (base + timedelta(days=i)).date(),
                "ticker": ticker,
                "open": 100.0 + i,
                "high": 102.0 + i,
                "low": 99.0 + i,
                "close": 101.0 + i,
                "volume": 1_000_000,
                "imputed": False,
            }
        )
    return pd.DataFrame(rows)


def _make_macro_df(indicator: str) -> pd.DataFrame:
    base = datetime(2024, 1, 1)
    rows = [
        {
            "indicator": indicator,
            "period": (base + timedelta(days=30 * i)).date(),
            "value": 5.0 + i,
            "unit": "%",
            "stale": False,
            "last_fetch_date": datetime.now(timezone.utc),
        }
        for i in range(6)
    ]
    return pd.DataFrame(rows)


def _build_dashboard() -> tuple[Dashboard, dict]:
    """Build a Dashboard with fully mocked dependencies."""
    tickers = ["1072.HK", "601012.SH"]
    articles = [_make_article(t, i) for t in tickers for i in range(10)]

    # Mock store
    store = MagicMock()
    store.query.return_value = articles

    # Mock scraper
    scraper = MagicMock()
    scraper.run_all.return_value = MagicMock(articles=articles, inserted=0, errors=[])

    # Mock clustering engine
    clustering_engine = MagicMock()
    clustering_engine.classify.side_effect = lambda arts: arts
    clustering_engine.extract_keywords.return_value = {
        t: {"Policy": ["solar", "energy", "grid", "power", "wind", "coal", "gas", "oil", "nuclear", "hydro"]}
        for t in tickers
    }

    # Mock sentiment scorer
    sentiment_scorer = MagicMock()
    sentiment_scorer.score_article.return_value = 0.3
    sentiment_df = pd.DataFrame(
        [
            {"week_start": datetime(2024, 1, 1).date(), "ticker": t, "mean_sentiment": 0.2}
            for t in tickers
        ]
    )
    sentiment_scorer.aggregate_weekly.return_value = sentiment_df

    # Mock price feed
    price_feed = MagicMock()
    price_feed.fetch.side_effect = lambda ticker, *args, **kwargs: _make_price_df(ticker)

    # Mock macro feed
    macro_feed = MagicMock()
    macro_feed.fetch_electricity_growth.return_value = _make_macro_df("electricity_growth")
    macro_feed.fetch_uhv_investment.return_value = _make_macro_df("uhv_investment")
    macro_feed.fetch_solar_asp.return_value = _make_macro_df("solar_asp")

    # Real renderer
    from src.rendering.renderer import Renderer

    renderer = Renderer()

    dashboard = Dashboard(
        store=store,
        scraper=scraper,
        clustering_engine=clustering_engine,
        sentiment_scorer=sentiment_scorer,
        price_feed=price_feed,
        macro_feed=macro_feed,
        renderer=renderer,
        refresh_interval_minutes=60,
        tickers=tickers,
        lookback_days=180,
    )

    mocks = {
        "store": store,
        "scraper": scraper,
        "clustering_engine": clustering_engine,
        "sentiment_scorer": sentiment_scorer,
        "price_feed": price_feed,
        "macro_feed": macro_feed,
    }
    return dashboard, mocks


# ---------------------------------------------------------------------------
# Test: component wiring (end-to-end smoke test)
# ---------------------------------------------------------------------------


class TestRefreshPipelineWiring:
    """Verify that refresh() correctly wires all pipeline components."""

    def test_scraper_called_on_refresh(self):
        dashboard, mocks = _build_dashboard()
        dashboard.refresh()
        mocks["scraper"].run_all.assert_called_once()

    def test_store_queried_for_each_ticker(self):
        dashboard, mocks = _build_dashboard()
        dashboard.refresh()
        assert mocks["store"].query.call_count == 2  # one per ticker

    def test_clustering_engine_called(self):
        dashboard, mocks = _build_dashboard()
        dashboard.refresh()
        mocks["clustering_engine"].classify.assert_called_once()

    def test_price_feed_called_for_each_ticker(self):
        dashboard, mocks = _build_dashboard()
        dashboard.refresh()
        assert mocks["price_feed"].fetch.call_count == 2

    def test_macro_feed_all_indicators_called(self):
        dashboard, mocks = _build_dashboard()
        dashboard.refresh()
        mocks["macro_feed"].fetch_electricity_growth.assert_called_once()
        mocks["macro_feed"].fetch_uhv_investment.assert_called_once()
        mocks["macro_feed"].fetch_solar_asp.assert_called_once()

    def test_refresh_returns_refresh_result(self):
        dashboard, _ = _build_dashboard()
        result = dashboard.refresh()
        assert isinstance(result, RefreshResult)

    def test_refresh_sets_finished_at(self):
        dashboard, _ = _build_dashboard()
        result = dashboard.refresh()
        assert result.finished_at is not None
        assert result.finished_at > result.started_at


# ---------------------------------------------------------------------------
# Test: all three modules produce non-empty Plotly figures
# ---------------------------------------------------------------------------


class TestDashboardRenderModules:
    """Assert all three modules produce non-empty Plotly figures."""

    def test_module_a_produces_figures(self):
        dashboard, _ = _build_dashboard()
        result = dashboard.refresh()
        assert len(result.module_a.figures) >= 1, "Module A should produce at least one figure"

    def test_module_b_produces_figures(self):
        dashboard, _ = _build_dashboard()
        result = dashboard.refresh()
        assert len(result.module_b.figures) >= 1, "Module B should produce at least one figure"

    def test_module_c_produces_figures(self):
        dashboard, _ = _build_dashboard()
        result = dashboard.refresh()
        assert len(result.module_c.figures) >= 1, "Module C should produce at least one figure"

    def test_module_a_figures_are_plotly(self):
        import plotly.graph_objects as go

        dashboard, _ = _build_dashboard()
        result = dashboard.refresh()
        for fig in result.module_a.figures:
            assert isinstance(fig, go.Figure)

    def test_module_b_figures_are_plotly(self):
        import plotly.graph_objects as go

        dashboard, _ = _build_dashboard()
        result = dashboard.refresh()
        for fig in result.module_b.figures:
            assert isinstance(fig, go.Figure)

    def test_module_c_figures_are_plotly(self):
        import plotly.graph_objects as go

        dashboard, _ = _build_dashboard()
        result = dashboard.refresh()
        for fig in result.module_c.figures:
            assert isinstance(fig, go.Figure)


# ---------------------------------------------------------------------------
# Test: per-module last-updated timestamps
# ---------------------------------------------------------------------------


class TestLastUpdatedTimestamps:
    """Verify per-module last-updated timestamps are set after refresh."""

    def test_module_a_last_updated_set(self):
        dashboard, _ = _build_dashboard()
        result = dashboard.refresh()
        assert result.module_a.last_updated is not None

    def test_module_b_last_updated_set(self):
        dashboard, _ = _build_dashboard()
        result = dashboard.refresh()
        assert result.module_b.last_updated is not None

    def test_module_c_last_updated_set(self):
        dashboard, _ = _build_dashboard()
        result = dashboard.refresh()
        assert result.module_c.last_updated is not None

    def test_last_updated_is_recent(self):
        dashboard, _ = _build_dashboard()
        before = datetime.now(timezone.utc)
        result = dashboard.refresh()
        after = datetime.now(timezone.utc)
        for module in [result.module_a, result.module_b, result.module_c]:
            assert before <= module.last_updated <= after


# ---------------------------------------------------------------------------
# Test: module failure shows cached output + error banner
# ---------------------------------------------------------------------------


class TestModuleFailureHandling:
    """Verify that module failures show cached output and error banners."""

    def test_module_a_error_captured_on_renderer_failure(self):
        dashboard, mocks = _build_dashboard()
        # First refresh to populate cache
        dashboard.refresh()
        # Now make renderer fail
        mocks["clustering_engine"].extract_keywords.side_effect = RuntimeError("NLP failure")
        result = dashboard.refresh()
        assert result.module_a.error is not None
        assert "NLP failure" in result.module_a.error

    def test_module_b_error_captured_on_sentiment_failure(self):
        dashboard, mocks = _build_dashboard()
        dashboard.refresh()
        mocks["sentiment_scorer"].aggregate_weekly.side_effect = RuntimeError("FinBERT down")
        result = dashboard.refresh()
        assert result.module_b.error is not None
        assert "FinBERT down" in result.module_b.error

    def test_module_c_error_captured_on_price_failure(self):
        dashboard, mocks = _build_dashboard()
        dashboard.refresh()
        mocks["price_feed"].fetch.side_effect = RuntimeError("Price API down")
        # Module C render will fail because price_df is empty
        # But the renderer itself may succeed with empty data; test that
        # the error is captured if renderer raises
        from src.rendering.renderer import Renderer

        original_module_c = Renderer.module_c

        def failing_module_c(self, price_df, macro_dfs):
            raise RuntimeError("Renderer module_c failed")

        with patch.object(Renderer, "module_c", failing_module_c):
            result = dashboard.refresh()
        assert result.module_c.error is not None

    def test_cached_figures_preserved_on_module_failure(self):
        """After a failure, cached figures from the previous successful refresh are preserved."""
        dashboard, mocks = _build_dashboard()
        first_result = dashboard.refresh()
        cached_figs = list(first_result.module_a.figures)

        # Make module A fail on next refresh
        mocks["clustering_engine"].extract_keywords.side_effect = RuntimeError("fail")
        second_result = dashboard.refresh()

        # Error is set
        assert second_result.module_a.error is not None
        # Cached figures are preserved
        assert len(second_result.module_a.figures) == len(cached_figs)

    def test_scraper_failure_does_not_abort_refresh(self):
        """If NewsScraper fails, the rest of the pipeline still runs."""
        dashboard, mocks = _build_dashboard()
        mocks["scraper"].run_all.side_effect = RuntimeError("Network error")
        result = dashboard.refresh()
        # Pipeline continues; modules still render from store data
        assert result.finished_at is not None


# ---------------------------------------------------------------------------
# Test: refresh cycle SLA (≤ 15 minutes with mock data)
# ---------------------------------------------------------------------------


class TestRefreshSLA:
    """Verify full refresh completes within 15-minute SLA using mock data."""

    def test_refresh_completes_within_sla(self):
        import time

        dashboard, _ = _build_dashboard()
        start = time.monotonic()
        result = dashboard.refresh()
        elapsed = time.monotonic() - start

        # With mocked data sources, should complete in well under 15 minutes
        assert elapsed < 900, f"Refresh took {elapsed:.1f}s, exceeds 15-minute SLA"
        assert result.finished_at is not None


# ---------------------------------------------------------------------------
# Test: theme drill-down
# ---------------------------------------------------------------------------


class TestThemeDrillDown:
    """Verify theme drill-down returns article headlines for a ticker/theme."""

    def test_drilldown_returns_headlines(self):
        dashboard, mocks = _build_dashboard()
        # Store returns articles with theme="Policy"
        articles = [_make_article("1072.HK", i, theme="Policy") for i in range(5)]
        mocks["store"].query.return_value = articles

        headlines = dashboard._get_headlines_for_theme("1072.HK", "Policy")
        assert len(headlines) == 5
        for h in headlines:
            assert "headline" in h
            assert "url" in h

    def test_drilldown_filters_by_theme(self):
        dashboard, mocks = _build_dashboard()
        articles = (
            [_make_article("1072.HK", i, theme="Policy") for i in range(3)]
            + [_make_article("1072.HK", i + 10, theme="Earnings") for i in range(2)]
        )
        mocks["store"].query.return_value = articles

        policy_headlines = dashboard._get_headlines_for_theme("1072.HK", "Policy")
        earnings_headlines = dashboard._get_headlines_for_theme("1072.HK", "Earnings")

        assert len(policy_headlines) == 3
        assert len(earnings_headlines) == 2

    def test_drilldown_returns_empty_on_store_failure(self):
        dashboard, mocks = _build_dashboard()
        mocks["store"].query.side_effect = RuntimeError("DB error")
        headlines = dashboard._get_headlines_for_theme("1072.HK", "Policy")
        assert headlines == []


# ---------------------------------------------------------------------------
# Test: theme distribution computation
# ---------------------------------------------------------------------------


class TestThemeDistribution:
    def test_compute_theme_distribution(self):
        dashboard, _ = _build_dashboard()
        articles = (
            [_make_article("1072.HK", i, theme="Policy") for i in range(4)]
            + [_make_article("1072.HK", i + 10, theme="Earnings") for i in range(2)]
            + [_make_article("601012.SH", i + 20, theme="Macro") for i in range(3)]
        )
        dist = dashboard._compute_theme_distribution(articles)
        assert dist["1072.HK"]["Policy"] == 4
        assert dist["1072.HK"]["Earnings"] == 2
        assert dist["601012.SH"]["Macro"] == 3

    def test_articles_without_theme_excluded(self):
        dashboard, _ = _build_dashboard()
        articles = [_make_article("1072.HK", i, theme=None) for i in range(5)]
        for a in articles:
            a.theme = None
        dist = dashboard._compute_theme_distribution(articles)
        assert dist == {}
