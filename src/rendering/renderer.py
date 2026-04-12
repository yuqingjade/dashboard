"""Renderer — Plotly chart generation for all three dashboard modules.

Module A: keyword bar charts + theme distribution (Requirements 2.5, 2.6)
Module B: sentiment time series + correlation table (Requirements 3.4, 3.5, 3.6)
"""

from __future__ import annotations

import logging

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.stats import pearsonr

from src.models.models import Event

logger = logging.getLogger(__name__)

TICKERS = ["1072.HK", "601012.SH"]
TICKER_COLORS = {"1072.HK": "#1f77b4", "601012.SH": "#ff7f0e"}
THEMES_ORDER = ["Policy", "Orders/Backlog", "Earnings", "Macro", "Competition"]
INSUFFICIENT_DATA = "Insufficient Data"


class Renderer:
    """Produces Plotly figures for all three dashboard modules."""

    # ------------------------------------------------------------------
    # Module A — keyword bar charts + theme distribution
    # ------------------------------------------------------------------

    def module_a(
        self,
        keywords: dict,
        theme_dist: dict,
    ) -> list:
        """Return a list of Plotly figures for Module A.

        Args:
            keywords: {ticker: {theme: [kw1, kw2, ...] | "Insufficient Data"}}
                      Output of ClusteringEngine.extract_keywords.
            theme_dist: {ticker: {theme: count}}
                        Article counts per theme per ticker.

        Returns:
            [keyword_fig, theme_dist_fig]
            - keyword_fig: side-by-side horizontal bar charts, one subplot per
              theme, showing top keywords for 1072.HK and 601012.SH.
            - theme_dist_fig: grouped bar chart showing % of articles per theme
              for each ticker.

        Validates: Requirements 2.5, 2.6
        """
        keyword_fig = self._build_keyword_figure(keywords)
        theme_dist_fig = self._build_theme_distribution_figure(theme_dist)
        return [keyword_fig, theme_dist_fig]

    # ------------------------------------------------------------------
    # Internal helpers — Module A
    # ------------------------------------------------------------------

    def _collect_themes(self, keywords: dict) -> list:
        """Return ordered list of themes present in the keywords dict."""
        all_themes = []
        for theme in THEMES_ORDER:
            for ticker in TICKERS:
                if keywords.get(ticker, {}).get(theme) is not None:
                    all_themes.append(theme)
                    break
        # Also include any themes not in THEMES_ORDER
        seen = set(all_themes)
        for ticker_kws in keywords.values():
            for theme in ticker_kws:
                if theme not in seen:
                    all_themes.append(theme)
                    seen.add(theme)
        return all_themes

    def _build_keyword_figure(self, keywords: dict) -> go.Figure:
        """Build side-by-side horizontal bar charts for top keywords per theme.

        Layout: one row per theme, two columns (one per ticker).
        Each cell shows a horizontal bar chart of the top-10 keywords.
        Req 2.5
        """
        all_themes = self._collect_themes(keywords)
        n_themes = max(len(all_themes), 1)
        n_cols = len(TICKERS)

        subplot_titles = []
        for theme in all_themes:
            for ticker in TICKERS:
                subplot_titles.append(f"{theme} — {ticker}")

        fig = make_subplots(
            rows=n_themes,
            cols=n_cols,
            subplot_titles=subplot_titles,
            horizontal_spacing=0.12,
            vertical_spacing=0.08,
        )

        for row_idx, theme in enumerate(all_themes, start=1):
            for col_idx, ticker in enumerate(TICKERS, start=1):
                kws = keywords.get(ticker, {}).get(theme)

                if kws is None or kws == INSUFFICIENT_DATA:
                    fig.add_trace(
                        go.Bar(
                            x=[0],
                            y=[INSUFFICIENT_DATA],
                            orientation="h",
                            marker_color="lightgrey",
                            showlegend=False,
                            hovertemplate=(
                                f"Theme: {theme}<br>"
                                f"Ticker: {ticker}<br>"
                                "Status: Insufficient Data<extra></extra>"
                            ),
                        ),
                        row=row_idx,
                        col=col_idx,
                    )
                else:
                    kw_list = list(kws)[:10]  # cap at top 10
                    # Rank-based scores: top keyword gets highest value
                    scores = list(range(len(kw_list), 0, -1))
                    fig.add_trace(
                        go.Bar(
                            x=scores,
                            y=kw_list,
                            orientation="h",
                            marker_color=TICKER_COLORS.get(ticker, "#636efa"),
                            showlegend=False,
                            hovertemplate=(
                                "Keyword: %{y}<br>"
                                "TF-IDF rank: %{x}<br>"
                                f"Theme: {theme}<br>"
                                f"Ticker: {ticker}<extra></extra>"
                            ),
                        ),
                        row=row_idx,
                        col=col_idx,
                    )

        fig.update_layout(
            title_text="Top Keywords per Theme (Module A)",
            height=max(300 * n_themes, 400),
            showlegend=False,
        )

        # Reverse y-axis so highest-ranked keyword appears at the top
        for row_idx in range(1, n_themes + 1):
            for col_idx in range(1, n_cols + 1):
                axis_key = "" if (row_idx == 1 and col_idx == 1) else str((row_idx - 1) * n_cols + col_idx)
                fig.update_layout(
                    **{f"yaxis{axis_key}": {"autorange": "reversed"}}
                )

        return fig

    def _build_theme_distribution_figure(self, theme_dist: dict) -> go.Figure:
        """Build a grouped bar chart showing % of articles per theme per ticker.

        Req 2.6
        """
        # Collect all themes across both tickers
        all_themes: list = []
        seen: set = set()
        for theme in THEMES_ORDER:
            for ticker in TICKERS:
                if theme in theme_dist.get(ticker, {}):
                    if theme not in seen:
                        all_themes.append(theme)
                        seen.add(theme)
                    break
        for ticker_dist in theme_dist.values():
            for theme in ticker_dist:
                if theme not in seen:
                    all_themes.append(theme)
                    seen.add(theme)

        fig = go.Figure()

        for ticker in TICKERS:
            dist = theme_dist.get(ticker, {})
            total = sum(dist.values()) or 1  # avoid division by zero
            pct_values = [round(dist.get(theme, 0) / total * 100, 2) for theme in all_themes]

            fig.add_trace(
                go.Bar(
                    name=ticker,
                    x=all_themes,
                    y=pct_values,
                    marker_color=TICKER_COLORS.get(ticker, "#636efa"),
                    hovertemplate=(
                        "Theme: %{x}<br>"
                        "Percentage: %{y:.1f}%<br>"
                        f"Ticker: {ticker}<extra></extra>"
                    ),
                )
            )

        fig.update_layout(
            title_text="Theme Distribution — % of Articles per Theme (Module A)",
            barmode="group",
            xaxis_title="Theme",
            yaxis_title="% of Articles",
            legend_title="Ticker",
            hovermode="x unified",
        )

        return fig

    # ------------------------------------------------------------------
    # Module B — sentiment time series + correlation table
    # ------------------------------------------------------------------

    def module_b(
        self,
        sentiment_df: pd.DataFrame,
        price_df: pd.DataFrame,
        events: list[Event],
    ) -> list[go.Figure]:
        """Return a list of Plotly figures for Module B.

        Args:
            sentiment_df: DataFrame with columns week_start, ticker, mean_sentiment.
                          Output of SentimentScorer.aggregate_weekly.
            price_df: DataFrame with columns date, ticker, close (daily price data).
                      Output of PriceFeed.fetch.
            events: List of Event objects for vertical annotation markers.

        Returns:
            [sentiment_chart, correlation_table_figure]
            - sentiment_chart: dual-line weekly sentiment time series with event
              annotations (vertical lines) for both tickers.
            - correlation_table_figure: Plotly Table showing Pearson r at lags
              0, 1, 2 weeks for each ticker.

        Validates: Requirements 3.4, 3.5, 3.6
        """
        sentiment_fig = self._build_sentiment_chart(sentiment_df, events)
        correlation_fig = self._build_correlation_table(sentiment_df, price_df)
        return [sentiment_fig, correlation_fig]

    # ------------------------------------------------------------------
    # Internal helpers — Module B
    # ------------------------------------------------------------------

    def _build_sentiment_chart(
        self,
        sentiment_df: pd.DataFrame,
        events: list[Event],
    ) -> go.Figure:
        """Build dual-line weekly sentiment time series with event annotations.

        Req 3.4, 3.5
        """
        fig = go.Figure()

        for ticker in TICKERS:
            ticker_df = sentiment_df[sentiment_df["ticker"] == ticker].copy()
            if ticker_df.empty:
                continue
            ticker_df = ticker_df.sort_values("week_start")

            fig.add_trace(
                go.Scatter(
                    x=ticker_df["week_start"].astype(str),
                    y=ticker_df["mean_sentiment"],
                    mode="lines+markers",
                    name=ticker,
                    line={"color": TICKER_COLORS.get(ticker, "#636efa")},
                    hovertemplate=(
                        "Date: %{x}<br>"
                        "Sentiment: %{y:.3f}<br>"
                        f"Series: {ticker}<extra></extra>"
                    ),
                )
            )

        # Add vertical markers for events (Req 3.5)
        shapes = []
        annotations = []
        for event in events:
            event_date_str = str(event.date)
            shapes.append(
                {
                    "type": "line",
                    "x0": event_date_str,
                    "x1": event_date_str,
                    "y0": 0,
                    "y1": 1,
                    "xref": "x",
                    "yref": "paper",
                    "line": {
                        "color": TICKER_COLORS.get(event.ticker, "grey"),
                        "width": 1.5,
                        "dash": "dot",
                    },
                }
            )
            annotations.append(
                {
                    "x": event_date_str,
                    "y": 1.02,
                    "xref": "x",
                    "yref": "paper",
                    "text": event.label,
                    "showarrow": False,
                    "textangle": -45,
                    "font": {"size": 9, "color": TICKER_COLORS.get(event.ticker, "grey")},
                }
            )

        fig.update_layout(
            title_text="Weekly Sentiment Score — 1072.HK vs 601012.SH (Module B)",
            xaxis_title="Week",
            yaxis_title="Mean Sentiment Score",
            legend_title="Ticker",
            hovermode="x unified",
            shapes=shapes,
            annotations=annotations,
        )

        return fig

    def _compute_correlations(
        self,
        sentiment_df: pd.DataFrame,
        price_df: pd.DataFrame,
    ) -> list[dict]:
        """Compute Pearson r at lags 0, 1, 2 weeks for each ticker.

        Returns a list of dicts with keys: ticker, lag_weeks, pearson_r.
        Req 3.6
        """
        results = []

        if sentiment_df.empty or price_df.empty:
            return results

        price_df = price_df.copy()
        price_df["date"] = pd.to_datetime(price_df["date"])
        price_df = price_df.sort_values(["ticker", "date"])

        # Weekly close (last close of each ISO week)
        price_df["week_start"] = (
            price_df["date"].dt.to_period("W-SUN").dt.start_time.dt.date
        )
        weekly_price = (
            price_df.groupby(["week_start", "ticker"])["close"]
            .last()
            .reset_index()
        )
        weekly_price = weekly_price.sort_values(["ticker", "week_start"])
        weekly_price["weekly_return"] = weekly_price.groupby("ticker")["close"].pct_change()

        for ticker in TICKERS:
            sent = (
                sentiment_df[sentiment_df["ticker"] == ticker]
                .sort_values("week_start")
                .set_index("week_start")["mean_sentiment"]
            )
            ret = (
                weekly_price[weekly_price["ticker"] == ticker]
                .sort_values("week_start")
                .set_index("week_start")["weekly_return"]
            )

            for lag in [0, 1, 2]:
                ret_shifted = ret.shift(-lag)
                aligned = pd.DataFrame(
                    {"sentiment": sent, "returns": ret_shifted}
                ).dropna()

                if len(aligned) < 2:
                    results.append({"ticker": ticker, "lag_weeks": lag, "pearson_r": float("nan")})
                    continue

                if aligned["sentiment"].std() == 0 or aligned["returns"].std() == 0:
                    results.append({"ticker": ticker, "lag_weeks": lag, "pearson_r": float("nan")})
                    continue

                r, _ = pearsonr(aligned["sentiment"], aligned["returns"])
                results.append({"ticker": ticker, "lag_weeks": lag, "pearson_r": r})

        return results

    def _build_correlation_table(
        self,
        sentiment_df: pd.DataFrame,
        price_df: pd.DataFrame,
    ) -> go.Figure:
        """Build a Plotly Table showing Pearson r at lags 0, 1, 2 for each ticker.

        Req 3.6
        """
        corr_rows = self._compute_correlations(sentiment_df, price_df)

        # Build table data: rows = lags, columns = ticker
        lag_labels = ["Lag 0 (same week)", "Lag 1 (1-week lead)", "Lag 2 (2-week lead)"]
        header_values = ["Lag"] + TICKERS

        # Map (ticker, lag) → pearson_r
        corr_map: dict[tuple, float] = {}
        for row in corr_rows:
            corr_map[(row["ticker"], row["lag_weeks"])] = row["pearson_r"]

        cell_rows: list[list] = []
        for lag_idx, lag in enumerate([0, 1, 2]):
            row_vals = [lag_labels[lag_idx]]
            for ticker in TICKERS:
                r = corr_map.get((ticker, lag), float("nan"))
                row_vals.append(f"{r:.3f}" if not (r != r) else "N/A")  # nan check
            cell_rows.append(row_vals)

        # Transpose: plotly Table expects column-major data
        col_data = [list(col) for col in zip(*cell_rows)]

        fig = go.Figure(
            data=[
                go.Table(
                    header=dict(
                        values=header_values,
                        fill_color="#2c3e50",
                        font=dict(color="white", size=12),
                        align="center",
                    ),
                    cells=dict(
                        values=col_data,
                        fill_color=[["#f5f5f5", "#ffffff", "#f5f5f5"]],
                        align="center",
                        font=dict(size=11),
                    ),
                )
            ]
        )

        fig.update_layout(
            title_text=(
                "Pearson Correlation: Weekly Sentiment vs Weekly Price Return "
                "(Lags 0 / 1 / 2 weeks) — Module B"
            ),
        )

        return fig

    # ------------------------------------------------------------------
    # Module C — price + macro overlay + volume/momentum
    # ------------------------------------------------------------------

    def module_c(
        self,
        price_df: pd.DataFrame,
        macro_dfs: dict,
    ) -> list[go.Figure]:
        """Return a list of Plotly figures for Module C.

        Args:
            price_df: DataFrame with columns date, ticker, open, high, low,
                      close, volume, imputed.  Output of PriceFeed.fetch.
            macro_dfs: dict with keys:
                - "electricity_growth": DataFrame with columns period, value
                - "uhv_investment":     DataFrame with columns period, value
                - "solar_asp":          DataFrame with columns period, value

        Returns:
            [multi_panel_fig]
            A single Plotly figure with four vertically stacked panels:
              1. Top:    Indexed_Price for both tickers (primary y) +
                         electricity growth YoY% (secondary y)
              2. Middle: UHV investment bar chart
              3. Lower:  Solar ASP line chart
              4. Bottom: 20-day rolling average volume + RSI(14) for both tickers

        Validates: Requirements 5.1–5.8
        """
        fig = self._build_module_c_figure(price_df, macro_dfs)
        return [fig]

    # ------------------------------------------------------------------
    # Internal helpers — Module C
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_indexed_price(price_df: pd.DataFrame) -> pd.DataFrame:
        """Normalise close prices to 100 on the first trading day per ticker.

        Req 5.1
        """
        result_frames = []
        for ticker in TICKERS:
            df = price_df[price_df["ticker"] == ticker].copy()
            if df.empty:
                continue
            df = df.sort_values("date").reset_index(drop=True)
            base = df.iloc[0]["close"]
            if base == 0:
                df["indexed_price"] = 100.0
            else:
                df["indexed_price"] = df["close"] / base * 100.0
            result_frames.append(df)
        if not result_frames:
            return pd.DataFrame(columns=["date", "ticker", "indexed_price"])
        return pd.concat(result_frames, ignore_index=True)

    @staticmethod
    def _compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
        """Compute RSI(period) for a price series."""
        delta = series.diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
        avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
        rs = avg_gain / avg_loss.replace(0, float("nan"))
        rsi = 100 - (100 / (1 + rs))
        return rsi

    def _build_module_c_figure(
        self,
        price_df: pd.DataFrame,
        macro_dfs: dict,
    ) -> go.Figure:
        """Build the five-panel Module C figure.

        Panel layout (rows):
          1 — Indexed_Price (primary y) + electricity growth (secondary y)
          2 — UHV investment bar chart
          3 — Solar ASP line chart
          4 — 20-day rolling average volume
          5 — RSI(14)
        """
        fig = make_subplots(
            rows=5,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.04,
            row_heights=[0.30, 0.15, 0.15, 0.20, 0.20],
            subplot_titles=[
                "Indexed Price (base=100) & Electricity Growth YoY%",
                "UHV Investment (CNY bn)",
                "Solar Module ASP (USD/W)",
                "Volume — 20-day Rolling Average",
                "RSI(14)",
            ],
            specs=[
                [{"secondary_y": True}],
                [{"secondary_y": False}],
                [{"secondary_y": False}],
                [{"secondary_y": False}],
                [{"secondary_y": False}],
            ],
        )

        # ---- Panel 1: Indexed Price ----
        indexed_df = self._compute_indexed_price(price_df)
        for ticker in TICKERS:
            df = indexed_df[indexed_df["ticker"] == ticker].sort_values("date")
            if df.empty:
                continue
            fig.add_trace(
                go.Scatter(
                    x=df["date"].astype(str),
                    y=df["indexed_price"],
                    mode="lines",
                    name=ticker,
                    line={"color": TICKER_COLORS.get(ticker, "#636efa"), "width": 2},
                    hovertemplate="Date: %{x}<br>Indexed Price: %{y:.2f}<br>"
                                  f"Series: {ticker}<extra></extra>",
                ),
                row=1, col=1, secondary_y=False,
            )

        # ---- Panel 1: Electricity growth (secondary y) ----
        elec_df = macro_dfs.get("electricity_growth", pd.DataFrame())
        if not elec_df.empty:
            elec_df = elec_df.copy().sort_values("period")
            fig.add_trace(
                go.Scatter(
                    x=elec_df["period"].astype(str),
                    y=elec_df["value"],
                    mode="lines+markers",
                    name="Electricity Growth YoY%",
                    line={"color": "#2ca02c", "dash": "dot", "width": 1.5},
                    marker={"size": 4},
                    hovertemplate="Date: %{x}<br>Elec Growth: %{y:.2f}%<extra></extra>",
                ),
                row=1, col=1, secondary_y=True,
            )

        # ---- Panel 2: UHV investment ----
        uhv_df = macro_dfs.get("uhv_investment", pd.DataFrame())
        if not uhv_df.empty:
            uhv_df = uhv_df.copy().sort_values("period")
            fig.add_trace(
                go.Bar(
                    x=uhv_df["period"].astype(str),
                    y=uhv_df["value"],
                    name="UHV Investment",
                    marker_color="#9467bd",
                    showlegend=True,
                    hovertemplate="Date: %{x}<br>UHV: %{y:.1f} CNY bn<extra></extra>",
                ),
                row=2, col=1,
            )

        # ---- Panel 3: Solar ASP ----
        asp_df = macro_dfs.get("solar_asp", pd.DataFrame())
        if not asp_df.empty:
            asp_df = asp_df.copy().sort_values("period")
            fig.add_trace(
                go.Scatter(
                    x=asp_df["period"].astype(str),
                    y=asp_df["value"],
                    mode="lines+markers",
                    name="Solar ASP",
                    line={"color": "#d62728", "width": 2},
                    marker={"size": 4},
                    hovertemplate="Date: %{x}<br>ASP: %{y:.3f} USD/W<extra></extra>",
                ),
                row=3, col=1,
            )

        # ---- Panels 4 & 5: Volume MA20 and RSI(14) ----
        if not price_df.empty:
            price_df_copy = price_df.copy()
            price_df_copy["date"] = pd.to_datetime(price_df_copy["date"])
            for ticker in TICKERS:
                df = (
                    price_df_copy[price_df_copy["ticker"] == ticker]
                    .sort_values("date")
                    .reset_index(drop=True)
                )
                if df.empty:
                    continue

                color = TICKER_COLORS.get(ticker, "#636efa")

                # Panel 4: Volume MA20
                df["vol_ma20"] = df["volume"].rolling(window=20, min_periods=1).mean()
                fig.add_trace(
                    go.Scatter(
                        x=df["date"].astype(str),
                        y=df["vol_ma20"],
                        mode="lines",
                        name=f"Vol MA20 {ticker}",
                        line={"color": color, "width": 1.5},
                        hovertemplate=f"Date: %{{x}}<br>Vol MA20: %{{y:,.0f}}<br>{ticker}<extra></extra>",
                    ),
                    row=4, col=1,
                )

                # Panel 5: RSI(14)
                df["rsi14"] = self._compute_rsi(df["close"], period=14)
                fig.add_trace(
                    go.Scatter(
                        x=df["date"].astype(str),
                        y=df["rsi14"],
                        mode="lines",
                        name=f"RSI(14) {ticker}",
                        line={"color": color, "width": 1.5, "dash": "dot"},
                        hovertemplate=f"Date: %{{x}}<br>RSI(14): %{{y:.1f}}<br>{ticker}<extra></extra>",
                    ),
                    row=5, col=1,
                )

            # RSI overbought/oversold reference lines
            fig.add_hline(y=70, line_dash="dash", line_color="red",
                          line_width=1, row=5, col=1)
            fig.add_hline(y=30, line_dash="dash", line_color="green",
                          line_width=1, row=5, col=1)

        # ---- Layout ----
        fig.update_layout(
            title_text="Module C — Price, Macro Overlay & Momentum",
            height=1300,
            hovermode="x unified",
            legend={
                "orientation": "h",
                "y": -0.04,
                "x": 0,
                "font": {"size": 11},
            },
            margin={"t": 60, "b": 80, "l": 60, "r": 60},
            plot_bgcolor="#fafafa",
        )

        # Y-axis labels
        fig.update_yaxes(title_text="Indexed Price", row=1, col=1, secondary_y=False,
                         title_font={"size": 11})
        fig.update_yaxes(title_text="Elec Growth %", row=1, col=1, secondary_y=True,
                         title_font={"size": 11}, showgrid=False)
        fig.update_yaxes(title_text="CNY bn", row=2, col=1, title_font={"size": 11})
        fig.update_yaxes(title_text="USD/W", row=3, col=1, title_font={"size": 11})
        fig.update_yaxes(title_text="Volume", row=4, col=1, title_font={"size": 11})
        fig.update_yaxes(title_text="RSI", row=5, col=1, range=[0, 100],
                         title_font={"size": 11})
        fig.update_xaxes(title_text="Date", row=5, col=1, title_font={"size": 11})

        # Clean up x-axes for non-bottom panels
        for row in range(1, 5):
            fig.update_xaxes(showticklabels=False, row=row, col=1)

        return fig

    # ------------------------------------------------------------------
    # Static export helper (matplotlib fallback)
    # ------------------------------------------------------------------

    def export_static(self, fig: go.Figure, path: str) -> None:
        """Export a Plotly figure to a static image file.

        Uses Plotly's write_image (requires kaleido or orca).
        Falls back gracefully if the export engine is unavailable.
        """
        try:
            fig.write_image(path)
            logger.info("Static export written to %s", path)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Static export failed (%s); skipping", exc)
