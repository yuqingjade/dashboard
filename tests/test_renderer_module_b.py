"""Unit tests for Renderer.module_b — sentiment time series and correlation table.

Validates: Requirements 3.4, 3.5, 3.6
"""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import plotly.graph_objects as go
import pytest

from src.models.models import Event
from src.rendering.renderer import Renderer, TICKERS


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def renderer() -> Renderer:
    return Renderer()


def _make_sentiment_df(n_weeks: int = 8) -> pd.DataFrame:
    """Build a minimal weekly sentiment DataFrame for both tickers."""
    rows = []
    base = date(2024, 1, 1)
    for i in range(n_weeks):
        week = base + timedelta(weeks=i)
        for j, ticker in enumerate(TICKERS):
            rows.append({
                "week_start": week,
                "ticker": ticker,
                "mean_sentiment": 0.1 * (i + 1) * (1 if j == 0 else -1),
            })
    return pd.DataFrame(rows)


def _make_price_df(n_days: int = 60) -> pd.DataFrame:
    """Build a minimal daily price DataFrame for both tickers."""
    rows = []
    base = date(2024, 1, 1)
    for i in range(n_days):
        d = base + timedelta(days=i)
        for j, ticker in enumerate(TICKERS):
            rows.append({
                "date": d,
                "ticker": ticker,
                "open": 10.0 + i * 0.05,
                "high": 10.5 + i * 0.05,
                "low": 9.5 + i * 0.05,
                "close": 10.0 + i * 0.05 + j * 0.1,
                "volume": 1000,
                "imputed": False,
            })
    return pd.DataFrame(rows)


@pytest.fixture
def sentiment_df() -> pd.DataFrame:
    return _make_sentiment_df()


@pytest.fixture
def price_df() -> pd.DataFrame:
    return _make_price_df()


@pytest.fixture
def events() -> list[Event]:
    return [
        Event(date=date(2024, 2, 1), label="Earnings Release", ticker="1072.HK"),
        Event(date=date(2024, 3, 15), label="Policy Announcement", ticker="601012.SH"),
    ]


# ---------------------------------------------------------------------------
# Return type and structure (Req 3.4)
# ---------------------------------------------------------------------------

class TestModuleBReturnStructure:
    def test_returns_list(self, renderer, sentiment_df, price_df, events):
        result = renderer.module_b(sentiment_df, price_df, events)
        assert isinstance(result, list)

    def test_returns_two_figures(self, renderer, sentiment_df, price_df, events):
        result = renderer.module_b(sentiment_df, price_df, events)
        assert len(result) == 2

    def test_both_figures_are_plotly(self, renderer, sentiment_df, price_df, events):
        result = renderer.module_b(sentiment_df, price_df, events)
        for fig in result:
            assert isinstance(fig, go.Figure)


# ---------------------------------------------------------------------------
# Sentiment time series chart (Req 3.4)
# ---------------------------------------------------------------------------

class TestSentimentChart:
    def test_chart_has_two_traces(self, renderer, sentiment_df, price_df, events):
        """One trace per ticker."""
        chart = renderer.module_b(sentiment_df, price_df, events)[0]
        assert len(chart.data) == 2

    def test_chart_traces_are_scatter(self, renderer, sentiment_df, price_df, events):
        chart = renderer.module_b(sentiment_df, price_df, events)[0]
        for trace in chart.data:
            assert isinstance(trace, go.Scatter)

    def test_chart_trace_names_match_tickers(self, renderer, sentiment_df, price_df, events):
        chart = renderer.module_b(sentiment_df, price_df, events)[0]
        trace_names = {t.name for t in chart.data}
        for ticker in TICKERS:
            assert ticker in trace_names

    def test_chart_has_title(self, renderer, sentiment_df, price_df, events):
        chart = renderer.module_b(sentiment_df, price_df, events)[0]
        assert chart.layout.title.text is not None
        assert len(chart.layout.title.text) > 0

    def test_chart_has_axis_labels(self, renderer, sentiment_df, price_df, events):
        chart = renderer.module_b(sentiment_df, price_df, events)[0]
        assert chart.layout.xaxis.title.text is not None
        assert chart.layout.yaxis.title.text is not None

    def test_chart_traces_have_hovertemplate(self, renderer, sentiment_df, price_df, events):
        chart = renderer.module_b(sentiment_df, price_df, events)[0]
        for trace in chart.data:
            assert trace.hovertemplate is not None

    def test_empty_sentiment_returns_figure(self, renderer, price_df, events):
        empty_df = pd.DataFrame(columns=["week_start", "ticker", "mean_sentiment"])
        result = renderer.module_b(empty_df, price_df, events)
        assert isinstance(result[0], go.Figure)


# ---------------------------------------------------------------------------
# Event annotations (Req 3.5)
# ---------------------------------------------------------------------------

class TestEventAnnotations:
    def test_events_produce_shapes(self, renderer, sentiment_df, price_df, events):
        """Each event should add a vertical line shape."""
        chart = renderer.module_b(sentiment_df, price_df, events)[0]
        assert len(chart.layout.shapes) == len(events)

    def test_event_shapes_are_vertical_lines(self, renderer, sentiment_df, price_df, events):
        chart = renderer.module_b(sentiment_df, price_df, events)[0]
        for shape in chart.layout.shapes:
            assert shape.type == "line"
            assert shape.x0 == shape.x1  # vertical: same x for top and bottom

    def test_no_events_produces_no_shapes(self, renderer, sentiment_df, price_df):
        chart = renderer.module_b(sentiment_df, price_df, [])[0]
        assert len(chart.layout.shapes) == 0

    def test_event_annotations_count(self, renderer, sentiment_df, price_df, events):
        """Each event should also produce a text annotation."""
        chart = renderer.module_b(sentiment_df, price_df, events)[0]
        assert len(chart.layout.annotations) == len(events)

    def test_event_annotation_labels(self, renderer, sentiment_df, price_df, events):
        chart = renderer.module_b(sentiment_df, price_df, events)[0]
        annotation_texts = {a.text for a in chart.layout.annotations}
        for event in events:
            assert event.label in annotation_texts


# ---------------------------------------------------------------------------
# Correlation table (Req 3.6)
# ---------------------------------------------------------------------------

class TestCorrelationTable:
    def test_table_is_plotly_figure(self, renderer, sentiment_df, price_df, events):
        table_fig = renderer.module_b(sentiment_df, price_df, events)[1]
        assert isinstance(table_fig, go.Figure)

    def test_table_has_one_trace(self, renderer, sentiment_df, price_df, events):
        table_fig = renderer.module_b(sentiment_df, price_df, events)[1]
        assert len(table_fig.data) == 1
        assert isinstance(table_fig.data[0], go.Table)

    def test_table_header_contains_tickers(self, renderer, sentiment_df, price_df, events):
        table_fig = renderer.module_b(sentiment_df, price_df, events)[1]
        header_vals = table_fig.data[0].header.values
        for ticker in TICKERS:
            assert any(ticker in str(v) for v in header_vals)

    def test_table_has_three_lag_rows(self, renderer, sentiment_df, price_df, events):
        """Table must have exactly 3 data rows (lag 0, 1, 2)."""
        table_fig = renderer.module_b(sentiment_df, price_df, events)[1]
        # cells.values is column-major; first column is the lag labels
        lag_col = table_fig.data[0].cells.values[0]
        assert len(lag_col) == 3

    def test_table_has_title(self, renderer, sentiment_df, price_df, events):
        table_fig = renderer.module_b(sentiment_df, price_df, events)[1]
        assert table_fig.layout.title.text is not None
        assert len(table_fig.layout.title.text) > 0

    def test_table_with_empty_data_returns_figure(self, renderer, events):
        empty_sent = pd.DataFrame(columns=["week_start", "ticker", "mean_sentiment"])
        empty_price = pd.DataFrame(columns=["date", "ticker", "close"])
        result = renderer.module_b(empty_sent, empty_price, events)
        assert isinstance(result[1], go.Figure)

    def test_correlation_values_are_numeric_or_na(self, renderer, sentiment_df, price_df, events):
        """Each cell in the ticker columns should be a float string or 'N/A'."""
        table_fig = renderer.module_b(sentiment_df, price_df, events)[1]
        # columns: [lag_col, ticker1_col, ticker2_col]
        for col in table_fig.data[0].cells.values[1:]:
            for cell in col:
                # Should be parseable as float or be "N/A"
                if cell != "N/A":
                    float(cell)  # raises ValueError if not numeric


# ---------------------------------------------------------------------------
# Wiring: SentimentScorer + PriceFeed output compatibility
# ---------------------------------------------------------------------------

class TestModuleBWiring:
    def test_accepts_aggregate_weekly_output_schema(self, renderer, price_df, events):
        """sentiment_df must accept the schema produced by SentimentScorer.aggregate_weekly."""
        # Minimal schema: week_start (date), ticker (str), mean_sentiment (float)
        df = pd.DataFrame([
            {"week_start": date(2024, 1, 1), "ticker": "1072.HK", "mean_sentiment": 0.5},
            {"week_start": date(2024, 1, 8), "ticker": "601012.SH", "mean_sentiment": -0.3},
        ])
        result = renderer.module_b(df, price_df, events)
        assert len(result) == 2

    def test_accepts_price_feed_output_schema(self, renderer, sentiment_df, events):
        """price_df must accept the schema produced by PriceFeed.fetch."""
        df = pd.DataFrame([
            {
                "date": date(2024, 1, i + 1),
                "ticker": "1072.HK",
                "open": 10.0, "high": 11.0, "low": 9.0,
                "close": 10.5, "volume": 500, "imputed": False,
            }
            for i in range(30)
        ])
        result = renderer.module_b(sentiment_df, df, events)
        assert len(result) == 2
