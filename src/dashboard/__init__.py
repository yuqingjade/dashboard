"""Dashboard — Dash web application composing all three analytical modules.

Wires together:
  NewsScraper → ArticleStore → ClusteringEngine → SentimentScorer
  PriceFeed → MacroFeed → Renderer

Refresh schedule: APScheduler IntervalTrigger(minutes=60) (configurable).
Manual refresh: button triggers refresh() pipeline; SLA ≤ 15 minutes.
Per-module last-updated timestamps and error banners on failure.
Theme drill-down: clicking a Theme shows article headlines for that ticker.

Requirements: 2.7, 6.1, 6.2, 6.3, 6.4, 6.5, 6.6
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------


@dataclass
class ModuleResult:
    """Holds the rendered figures and metadata for a single module."""

    figures: list = field(default_factory=list)
    last_updated: datetime | None = None
    error: str | None = None


@dataclass
class RefreshResult:
    """Outcome of a full pipeline refresh cycle."""

    module_a: ModuleResult = field(default_factory=ModuleResult)
    module_b: ModuleResult = field(default_factory=ModuleResult)
    module_c: ModuleResult = field(default_factory=ModuleResult)
    started_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    finished_at: datetime | None = None
    success: bool = True


# ---------------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------------


class Dashboard:
    """Composes all three analytical modules into a single Dash web application.

    Parameters
    ----------
    store:
        ArticleStore instance for persisting and querying articles.
    scraper:
        NewsScraper instance for fetching news.
    clustering_engine:
        ClusteringEngine instance for theme classification and keyword extraction.
    sentiment_scorer:
        SentimentScorer instance for article scoring and weekly aggregation.
    price_feed:
        PriceFeed instance for OHLCV data.
    macro_feed:
        MacroFeed instance for macro indicator data.
    renderer:
        Renderer instance for producing Plotly figures.
    refresh_interval_minutes:
        How often the scheduler triggers a full refresh (default 60).
    tickers:
        List of ticker symbols to process.
    lookback_days:
        Rolling lookback window in days (default 180).
    """

    def __init__(
        self,
        store: Any,
        scraper: Any,
        clustering_engine: Any,
        sentiment_scorer: Any,
        price_feed: Any,
        macro_feed: Any,
        renderer: Any,
        refresh_interval_minutes: int = 60,
        tickers: list[str] | None = None,
        lookback_days: int = 180,
    ) -> None:
        self._store = store
        self._scraper = scraper
        self._clustering_engine = clustering_engine
        self._sentiment_scorer = sentiment_scorer
        self._price_feed = price_feed
        self._macro_feed = macro_feed
        self._renderer = renderer
        self._refresh_interval_minutes = refresh_interval_minutes
        self._tickers = tickers or ["1072.HK", "601012.SH"]
        self._lookback_days = lookback_days

        # Cache: last successful result per module
        self._cache: RefreshResult = RefreshResult()
        self._cache_lock = threading.Lock()

        # APScheduler instance (created lazily in build())
        self._scheduler: Any = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def refresh(self) -> RefreshResult:
        """Run the full pipeline and update the module cache.

        Pipeline:
          NewsScraper → ArticleStore → ClusteringEngine → SentimentScorer
          → PriceFeed → MacroFeed → Renderer

        Each module is executed independently; exceptions are caught and
        stored as error banners while the cached output is preserved.

        Returns
        -------
        RefreshResult
            Contains per-module figures, timestamps, and any error messages.
        """
        result = RefreshResult(started_at=datetime.now(timezone.utc))
        since = datetime.now(timezone.utc) - timedelta(days=self._lookback_days)

        # ---- Step 1: Ingest news ----
        try:
            self._scraper.run_all()
            logger.info("NewsScraper.run_all() completed")
        except Exception as exc:
            logger.error("NewsScraper failed: %s", exc)
            # Non-fatal: continue with whatever is already in the store

        # ---- Step 2: Load articles from store ----
        all_articles: list = []
        for ticker in self._tickers:
            try:
                articles = self._store.query(ticker, since)
                all_articles.extend(articles)
            except Exception as exc:
                logger.error("ArticleStore.query failed for %s: %s", ticker, exc)

        # ---- Step 3: Classify themes ----
        try:
            all_articles = self._clustering_engine.classify(all_articles)
        except Exception as exc:
            logger.error("ClusteringEngine.classify failed: %s", exc)

        # ---- Step 4: Score sentiment ----
        try:
            all_articles = self._sentiment_scorer_score_all(all_articles)
        except Exception as exc:
            logger.error("SentimentScorer failed: %s", exc)

        # ---- Step 5: Fetch price data ----
        price_frames: list[pd.DataFrame] = []
        for ticker in self._tickers:
            try:
                df = self._price_feed.fetch(ticker, self._lookback_days)
                df["ticker"] = ticker
                price_frames.append(df)
            except Exception as exc:
                logger.error("PriceFeed.fetch failed for %s: %s", ticker, exc)

        price_df = pd.concat(price_frames, ignore_index=True) if price_frames else pd.DataFrame()

        # ---- Step 6: Fetch macro data ----
        macro_dfs: dict[str, pd.DataFrame] = {}
        for indicator, fetch_fn in [
            ("electricity_growth", self._macro_feed.fetch_electricity_growth),
            ("uhv_investment", self._macro_feed.fetch_uhv_investment),
            ("solar_asp", self._macro_feed.fetch_solar_asp),
        ]:
            try:
                macro_dfs[indicator] = fetch_fn()
            except Exception as exc:
                logger.error("MacroFeed.%s failed: %s", indicator, exc)
                macro_dfs[indicator] = pd.DataFrame()

        # ---- Step 7: Render Module A ----
        result.module_a = self._render_module_a(all_articles)

        # ---- Step 8: Render Module B ----
        result.module_b = self._render_module_b(all_articles, price_df)

        # ---- Step 9: Render Module C ----
        result.module_c = self._render_module_c(price_df, macro_dfs)

        result.finished_at = datetime.now(timezone.utc)
        result.success = not any(
            m.error for m in [result.module_a, result.module_b, result.module_c]
        )

        # Update cache (preserve cached figures on per-module failure)
        with self._cache_lock:
            if result.module_a.figures:
                self._cache.module_a = result.module_a
            elif result.module_a.error:
                self._cache.module_a.error = result.module_a.error
            if result.module_b.figures:
                self._cache.module_b = result.module_b
            elif result.module_b.error:
                self._cache.module_b.error = result.module_b.error
            if result.module_c.figures:
                self._cache.module_c = result.module_c
            elif result.module_c.error:
                self._cache.module_c.error = result.module_c.error

        logger.info(
            "Refresh completed in %.1f s",
            (result.finished_at - result.started_at).total_seconds(),
        )
        return result

    def build(self) -> Any:
        """Build and return the Dash application.

        Composes all three module renderers into a single tabbed layout.
        Wires up:
          - APScheduler IntervalTrigger for automatic refresh
          - Manual refresh button
          - Per-module last-updated timestamps
          - Error banners on module failure
          - Theme drill-down: clicking a Theme shows article headlines

        Returns
        -------
        dash.Dash
            The configured Dash application instance.
        """
        import dash
        from dash import Input, Output, State, dcc, html

        app = dash.Dash(
            __name__,
            title="Dongfang / LONGi Pair Trade Dashboard",
            suppress_callback_exceptions=True,
        )

        app.layout = self._build_layout()
        self._register_callbacks(app)
        self._start_scheduler(app)

        return app

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def _build_layout(self) -> Any:
        """Build the Dash layout with tabs for each module."""
        from dash import dcc, html

        return html.Div(
            [
                # Header
                html.Div(
                    [
                        html.H1(
                            "Dongfang / LONGi Pair Trade Dashboard",
                            style={"display": "inline-block", "marginRight": "20px"},
                        ),
                        html.Button(
                            "🔄 Refresh Now",
                            id="refresh-btn",
                            n_clicks=0,
                            style={
                                "fontSize": "14px",
                                "padding": "8px 16px",
                                "cursor": "pointer",
                                "verticalAlign": "middle",
                            },
                        ),
                        dcc.Loading(
                            id="refresh-loading",
                            type="circle",
                            children=html.Div(id="refresh-status", style={"display": "inline-block", "marginLeft": "10px"}),
                        ),
                    ],
                    style={"padding": "10px 20px", "borderBottom": "1px solid #ddd"},
                ),
                # Interval trigger for auto-refresh
                dcc.Interval(
                    id="auto-refresh-interval",
                    interval=self._refresh_interval_minutes * 60 * 1000,  # ms
                    n_intervals=0,
                ),
                # Store for refresh trigger (combines button + interval)
                dcc.Store(id="refresh-trigger-store", data=0),
                # Store for drill-down state: {ticker, theme}
                dcc.Store(id="drilldown-store", data=None),
                # Tabs
                dcc.Tabs(
                    id="main-tabs",
                    value="tab-a",
                    children=[
                        dcc.Tab(label="Module A — News Clustering", value="tab-a"),
                        dcc.Tab(label="Module B — Sentiment Analysis", value="tab-b"),
                        dcc.Tab(label="Module C — Price & Macro", value="tab-c"),
                    ],
                ),
                # Tab content area
                html.Div(id="tab-content", style={"padding": "20px"}),
                # Theme drill-down modal / panel
                html.Div(
                    id="drilldown-panel",
                    style={
                        "display": "none",
                        "position": "fixed",
                        "top": "10%",
                        "left": "10%",
                        "width": "80%",
                        "maxHeight": "70vh",
                        "overflowY": "auto",
                        "backgroundColor": "white",
                        "border": "2px solid #333",
                        "borderRadius": "8px",
                        "padding": "20px",
                        "zIndex": 1000,
                        "boxShadow": "0 4px 20px rgba(0,0,0,0.3)",
                    },
                    children=[
                        html.Div(
                            [
                                html.H3(id="drilldown-title", style={"display": "inline-block"}),
                                html.Button(
                                    "✕ Close",
                                    id="drilldown-close-btn",
                                    style={"float": "right", "cursor": "pointer"},
                                ),
                            ]
                        ),
                        html.Div(id="drilldown-content"),
                    ],
                ),
            ],
            style={"fontFamily": "Arial, sans-serif"},
        )

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------

    def _register_callbacks(self, app: Any) -> None:
        """Register all Dash callbacks."""
        from dash import Input, Output, State, callback_context, dcc, html
        import plotly.graph_objects as go

        # ---- Combine refresh triggers ----
        @app.callback(
            Output("refresh-trigger-store", "data"),
            Input("refresh-btn", "n_clicks"),
            Input("auto-refresh-interval", "n_intervals"),
            State("refresh-trigger-store", "data"),
            prevent_initial_call=False,
        )
        def _combine_refresh_triggers(n_clicks, n_intervals, current):
            return (current or 0) + 1

        # ---- Run refresh pipeline ----
        @app.callback(
            Output("refresh-status", "children"),
            Input("refresh-trigger-store", "data"),
            prevent_initial_call=True,
        )
        def _run_refresh(trigger):
            try:
                result = self.refresh()
                ts = result.finished_at.strftime("%Y-%m-%d %H:%M UTC") if result.finished_at else "—"
                return f"Last refreshed: {ts}"
            except Exception as exc:
                logger.error("Dashboard refresh failed: %s", exc)
                return f"Refresh failed: {exc}"

        # ---- Render tab content ----
        @app.callback(
            Output("tab-content", "children"),
            Input("main-tabs", "value"),
            Input("refresh-trigger-store", "data"),
        )
        def _render_tab(tab, _trigger):
            with self._cache_lock:
                cache = self._cache

            if tab == "tab-a":
                return self._render_tab_a(cache.module_a)
            elif tab == "tab-b":
                return self._render_tab_b(cache.module_b)
            elif tab == "tab-c":
                return self._render_tab_c(cache.module_c)
            return html.Div("Unknown tab")

        # ---- Theme drill-down: open panel ----
        @app.callback(
            Output("drilldown-store", "data"),
            Input("theme-dist-fig", "clickData"),
            prevent_initial_call=True,
        )
        def _open_drilldown(click_data):
            if click_data is None:
                return None
            try:
                point = click_data["points"][0]
                theme = point.get("x")
                ticker = point.get("curveNumber")
                # curveNumber maps to TICKERS index
                tickers = self._tickers
                ticker_name = tickers[ticker] if isinstance(ticker, int) and ticker < len(tickers) else None
                if theme and ticker_name:
                    return {"ticker": ticker_name, "theme": theme}
            except (KeyError, IndexError, TypeError):
                pass
            return None

        # ---- Theme drill-down: render panel ----
        @app.callback(
            Output("drilldown-panel", "style"),
            Output("drilldown-title", "children"),
            Output("drilldown-content", "children"),
            Input("drilldown-store", "data"),
            Input("drilldown-close-btn", "n_clicks"),
            prevent_initial_call=True,
        )
        def _render_drilldown(drilldown_data, close_clicks):
            from dash import callback_context as ctx
            from dash import html

            hidden_style = {
                "display": "none",
                "position": "fixed",
                "top": "10%",
                "left": "10%",
                "width": "80%",
                "maxHeight": "70vh",
                "overflowY": "auto",
                "backgroundColor": "white",
                "border": "2px solid #333",
                "borderRadius": "8px",
                "padding": "20px",
                "zIndex": 1000,
                "boxShadow": "0 4px 20px rgba(0,0,0,0.3)",
            }
            visible_style = {**hidden_style, "display": "block"}

            triggered = [t["prop_id"] for t in ctx.triggered]
            if "drilldown-close-btn.n_clicks" in triggered:
                return hidden_style, "", []

            if not drilldown_data:
                return hidden_style, "", []

            ticker = drilldown_data.get("ticker", "")
            theme = drilldown_data.get("theme", "")
            headlines = self._get_headlines_for_theme(ticker, theme)

            title = f"Headlines — {theme} | {ticker}"
            if not headlines:
                content = html.P("No articles found for this theme and ticker.")
            else:
                content = html.Ul(
                    [
                        html.Li(
                            html.A(h["headline"], href=h.get("url", "#"), target="_blank")
                            if h.get("url")
                            else html.Span(h["headline"])
                        )
                        for h in headlines
                    ]
                )

            return visible_style, title, content

    # ------------------------------------------------------------------
    # Tab renderers
    # ------------------------------------------------------------------

    def _render_tab_a(self, module_result: ModuleResult) -> Any:
        """Render Module A tab content."""
        from dash import dcc, html

        children = [
            self._timestamp_banner("Module A — News Clustering", module_result),
        ]

        if module_result.error and not module_result.figures:
            children.append(self._error_banner("Module A", module_result.error))
            return html.Div(children)

        if module_result.error:
            children.append(self._error_banner("Module A", module_result.error))

        if len(module_result.figures) >= 1:
            children.append(
                dcc.Graph(
                    id="keyword-fig",
                    figure=module_result.figures[0],
                    style={"height": "600px"},
                )
            )
        if len(module_result.figures) >= 2:
            children.append(
                dcc.Graph(
                    id="theme-dist-fig",
                    figure=module_result.figures[1],
                    style={"height": "400px"},
                    config={"displayModeBar": True},
                )
            )
            children.append(
                html.P(
                    "💡 Click a bar in the Theme Distribution chart to see article headlines.",
                    style={"color": "#666", "fontStyle": "italic"},
                )
            )

        if not module_result.figures:
            children.append(html.P("No data available. Click 'Refresh Now' to load data."))

        return html.Div(children)

    def _render_tab_b(self, module_result: ModuleResult) -> Any:
        """Render Module B tab content."""
        from dash import dcc, html

        children = [
            self._timestamp_banner("Module B — Sentiment Analysis", module_result),
        ]

        if module_result.error and not module_result.figures:
            children.append(self._error_banner("Module B", module_result.error))
            return html.Div(children)

        if module_result.error:
            children.append(self._error_banner("Module B", module_result.error))

        for i, fig in enumerate(module_result.figures):
            children.append(
                dcc.Graph(
                    id=f"module-b-fig-{i}",
                    figure=fig,
                    style={"height": "500px" if i == 0 else "300px"},
                )
            )

        if not module_result.figures:
            children.append(html.P("No data available. Click 'Refresh Now' to load data."))

        return html.Div(children)

    def _render_tab_c(self, module_result: ModuleResult) -> Any:
        """Render Module C tab content."""
        from dash import dcc, html

        children = [
            self._timestamp_banner("Module C — Price & Macro Overlay", module_result),
        ]

        if module_result.error and not module_result.figures:
            children.append(self._error_banner("Module C", module_result.error))
            return html.Div(children)

        if module_result.error:
            children.append(self._error_banner("Module C", module_result.error))

        for i, fig in enumerate(module_result.figures):
            children.append(
                dcc.Graph(
                    id=f"module-c-fig-{i}",
                    figure=fig,
                    style={"height": "1100px"},
                )
            )

        if not module_result.figures:
            children.append(html.P("No data available. Click 'Refresh Now' to load data."))

        return html.Div(children)

    # ------------------------------------------------------------------
    # UI helpers
    # ------------------------------------------------------------------

    def _timestamp_banner(self, module_name: str, result: ModuleResult) -> Any:
        """Return a small div showing the last-updated timestamp for a module."""
        from dash import html

        if result.last_updated:
            ts = result.last_updated.strftime("%Y-%m-%d %H:%M UTC")
            text = f"{module_name} — Last updated: {ts}"
            color = "#2ecc71"
        else:
            text = f"{module_name} — Not yet loaded"
            color = "#95a5a6"

        return html.Div(
            text,
            style={
                "backgroundColor": color,
                "color": "white",
                "padding": "6px 12px",
                "borderRadius": "4px",
                "marginBottom": "10px",
                "fontSize": "13px",
            },
        )

    def _error_banner(self, module_name: str, error: str) -> Any:
        """Return an error banner div for a failed module."""
        from dash import html

        return html.Div(
            [
                html.Strong(f"⚠ {module_name} failed: "),
                html.Span(error),
            ],
            style={
                "backgroundColor": "#e74c3c",
                "color": "white",
                "padding": "8px 14px",
                "borderRadius": "4px",
                "marginBottom": "10px",
                "fontSize": "13px",
            },
        )

    # ------------------------------------------------------------------
    # Per-module render helpers
    # ------------------------------------------------------------------

    def _render_module_a(self, articles: list) -> ModuleResult:
        """Run Module A rendering; return ModuleResult with figures or error."""
        try:
            keywords = self._clustering_engine.extract_keywords(articles)
            theme_dist = self._compute_theme_distribution(articles)
            figures = self._renderer.module_a(keywords, theme_dist)
            return ModuleResult(
                figures=figures,
                last_updated=datetime.now(timezone.utc),
            )
        except Exception as exc:
            logger.error("Module A render failed: %s", exc)
            with self._cache_lock:
                cached_figs = self._cache.module_a.figures
            return ModuleResult(
                figures=cached_figs,
                last_updated=self._cache.module_a.last_updated,
                error=str(exc),
            )

    def _render_module_b(self, articles: list, price_df: pd.DataFrame) -> ModuleResult:
        """Run Module B rendering; return ModuleResult with figures or error."""
        try:
            sentiment_df = self._sentiment_scorer.aggregate_weekly(articles)
            figures = self._renderer.module_b(sentiment_df, price_df, events=[])
            return ModuleResult(
                figures=figures,
                last_updated=datetime.now(timezone.utc),
            )
        except Exception as exc:
            logger.error("Module B render failed: %s", exc)
            with self._cache_lock:
                cached_figs = self._cache.module_b.figures
            return ModuleResult(
                figures=cached_figs,
                last_updated=self._cache.module_b.last_updated,
                error=str(exc),
            )

    def _render_module_c(
        self, price_df: pd.DataFrame, macro_dfs: dict
    ) -> ModuleResult:
        """Run Module C rendering; return ModuleResult with figures or error."""
        try:
            figures = self._renderer.module_c(price_df, macro_dfs)
            return ModuleResult(
                figures=figures,
                last_updated=datetime.now(timezone.utc),
            )
        except Exception as exc:
            logger.error("Module C render failed: %s", exc)
            with self._cache_lock:
                cached_figs = self._cache.module_c.figures
            return ModuleResult(
                figures=cached_figs,
                last_updated=self._cache.module_c.last_updated,
                error=str(exc),
            )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _sentiment_scorer_score_all(self, articles: list) -> list:
        """Score all articles in-place; log and skip failures."""
        for article in articles:
            try:
                article.sentiment_score = self._sentiment_scorer.score_article(article)
            except Exception as exc:
                logger.error(
                    "Sentiment scoring failed",
                    extra={"article_id": article.id, "error": str(exc)},
                )
        return articles

    def _compute_theme_distribution(self, articles: list) -> dict:
        """Compute article counts per theme per ticker.

        Returns {ticker: {theme: count}}
        """
        dist: dict[str, dict[str, int]] = {}
        for article in articles:
            if article.theme is None:
                continue
            ticker_dist = dist.setdefault(article.ticker, {})
            ticker_dist[article.theme] = ticker_dist.get(article.theme, 0) + 1
        return dist

    def _get_headlines_for_theme(self, ticker: str, theme: str) -> list[dict]:
        """Return article headlines for a given ticker and theme.

        Used by the theme drill-down feature (Requirement 2.7).
        """
        since = datetime.now(timezone.utc) - timedelta(days=self._lookback_days)
        try:
            articles = self._store.query(ticker, since)
        except Exception as exc:
            logger.error("ArticleStore.query failed in drill-down: %s", exc)
            return []

        return [
            {"headline": a.headline, "url": a.url, "published_at": str(a.published_at)}
            for a in articles
            if a.theme == theme
        ]

    # ------------------------------------------------------------------
    # Scheduler
    # ------------------------------------------------------------------

    def _start_scheduler(self, app: Any) -> None:
        """Start APScheduler with an IntervalTrigger for background refresh."""
        try:
            from apscheduler.schedulers.background import BackgroundScheduler
            from apscheduler.triggers.interval import IntervalTrigger

            self._scheduler = BackgroundScheduler()
            self._scheduler.add_job(
                func=self.refresh,
                trigger=IntervalTrigger(minutes=self._refresh_interval_minutes),
                id="dashboard_refresh",
                name="Dashboard full pipeline refresh",
                replace_existing=True,
            )
            self._scheduler.start()
            logger.info(
                "APScheduler started with IntervalTrigger(minutes=%d)",
                self._refresh_interval_minutes,
            )
        except Exception as exc:
            logger.warning("APScheduler could not be started: %s", exc)

    def stop_scheduler(self) -> None:
        """Stop the background scheduler gracefully."""
        if self._scheduler is not None:
            try:
                self._scheduler.shutdown(wait=False)
                logger.info("APScheduler stopped")
            except Exception as exc:
                logger.warning("APScheduler shutdown error: %s", exc)
