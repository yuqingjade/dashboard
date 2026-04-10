"""Unit tests for Renderer.module_a — keyword bar charts and theme distribution.

Validates: Requirements 2.5, 2.6
"""

from __future__ import annotations

import pytest
import plotly.graph_objects as go

from src.rendering.renderer import Renderer, TICKERS, INSUFFICIENT_DATA


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def renderer() -> Renderer:
    return Renderer()


@pytest.fixture
def full_keywords() -> dict:
    """Keywords dict with data for both tickers across multiple themes."""
    return {
        "1072.HK": {
            "Policy": ["subsidy", "regulation", "approval", "permit", "tariff",
                       "incentive", "quota", "carbon", "green", "mandate"],
            "Earnings": ["revenue", "profit", "EPS", "margin", "guidance",
                         "beat", "miss", "EBITDA", "cash", "dividend"],
        },
        "601012.SH": {
            "Policy": ["policy", "government", "support", "fund", "reform",
                       "standard", "compliance", "law", "rule", "decree"],
            "Earnings": ["income", "loss", "quarterly", "annual", "results",
                         "forecast", "outlook", "growth", "decline", "yield"],
        },
    }


@pytest.fixture
def full_theme_dist() -> dict:
    """Theme distribution dict with counts for both tickers."""
    return {
        "1072.HK": {"Policy": 20, "Earnings": 15, "Macro": 5},
        "601012.SH": {"Policy": 10, "Earnings": 25, "Macro": 8},
    }


@pytest.fixture
def insufficient_keywords() -> dict:
    """Keywords dict where some themes have Insufficient Data."""
    return {
        "1072.HK": {
            "Policy": INSUFFICIENT_DATA,
            "Earnings": ["revenue", "profit", "EPS", "margin", "guidance",
                         "beat", "miss", "EBITDA", "cash", "dividend"],
        },
        "601012.SH": {
            "Policy": ["policy", "government", "support", "fund", "reform",
                       "standard", "compliance", "law", "rule", "decree"],
            "Earnings": INSUFFICIENT_DATA,
        },
    }


# ---------------------------------------------------------------------------
# module_a return type and structure
# ---------------------------------------------------------------------------

class TestModuleAReturnStructure:
    def test_returns_list(self, renderer, full_keywords, full_theme_dist):
        result = renderer.module_a(full_keywords, full_theme_dist)
        assert isinstance(result, list)

    def test_returns_two_figures(self, renderer, full_keywords, full_theme_dist):
        result = renderer.module_a(full_keywords, full_theme_dist)
        assert len(result) == 2

    def test_both_figures_are_plotly(self, renderer, full_keywords, full_theme_dist):
        result = renderer.module_a(full_keywords, full_theme_dist)
        for fig in result:
            assert isinstance(fig, go.Figure)


# ---------------------------------------------------------------------------
# Keyword figure (Req 2.5)
# ---------------------------------------------------------------------------

class TestKeywordFigure:
    def test_keyword_fig_has_traces(self, renderer, full_keywords, full_theme_dist):
        """Keyword figure must contain at least one trace."""
        keyword_fig = renderer.module_a(full_keywords, full_theme_dist)[0]
        assert len(keyword_fig.data) > 0

    def test_keyword_fig_title(self, renderer, full_keywords, full_theme_dist):
        """Keyword figure should have a descriptive title."""
        keyword_fig = renderer.module_a(full_keywords, full_theme_dist)[0]
        assert keyword_fig.layout.title.text is not None
        assert len(keyword_fig.layout.title.text) > 0

    def test_keyword_traces_are_horizontal_bars(self, renderer, full_keywords, full_theme_dist):
        """All traces in the keyword figure must be horizontal bar charts."""
        keyword_fig = renderer.module_a(full_keywords, full_theme_dist)[0]
        for trace in keyword_fig.data:
            assert isinstance(trace, go.Bar)
            assert trace.orientation == "h"

    def test_keyword_traces_have_hovertemplate(self, renderer, full_keywords, full_theme_dist):
        """Each trace must have a hovertemplate set."""
        keyword_fig = renderer.module_a(full_keywords, full_theme_dist)[0]
        for trace in keyword_fig.data:
            assert trace.hovertemplate is not None

    def test_keyword_fig_covers_both_tickers(self, renderer, full_keywords, full_theme_dist):
        """Subplot titles should reference both tickers."""
        keyword_fig = renderer.module_a(full_keywords, full_theme_dist)[0]
        # Subplot titles are stored in layout annotations
        annotation_texts = [a.text for a in keyword_fig.layout.annotations]
        hk_found = any("1072.HK" in t for t in annotation_texts)
        sh_found = any("601012.SH" in t for t in annotation_texts)
        assert hk_found, "1072.HK not found in subplot titles"
        assert sh_found, "601012.SH not found in subplot titles"

    def test_keyword_top_10_limit(self, renderer, full_theme_dist):
        """Keywords list longer than 10 should be capped at 10 bars."""
        long_keywords = {
            "1072.HK": {
                "Policy": [f"kw{i}" for i in range(20)],  # 20 keywords
            },
            "601012.SH": {
                "Policy": [f"kw{i}" for i in range(15)],  # 15 keywords
            },
        }
        keyword_fig = renderer.module_a(long_keywords, full_theme_dist)[0]
        # Each bar trace's y-axis should have at most 10 items
        for trace in keyword_fig.data:
            if trace.y is not None and trace.y != (INSUFFICIENT_DATA,):
                assert len(trace.y) <= 10, f"Expected ≤10 keywords, got {len(trace.y)}"


# ---------------------------------------------------------------------------
# Insufficient Data handling (Req 2.5)
# ---------------------------------------------------------------------------

class TestInsufficientDataHandling:
    def test_insufficient_data_does_not_raise(self, renderer, insufficient_keywords, full_theme_dist):
        """module_a must not raise when some themes have Insufficient Data."""
        result = renderer.module_a(insufficient_keywords, full_theme_dist)
        assert len(result) == 2

    def test_insufficient_data_trace_is_grey(self, renderer, insufficient_keywords, full_theme_dist):
        """Insufficient Data traces should use a grey marker color."""
        keyword_fig = renderer.module_a(insufficient_keywords, full_theme_dist)[0]
        grey_traces = [
            t for t in keyword_fig.data
            if t.marker.color == "lightgrey"
        ]
        assert len(grey_traces) > 0, "Expected at least one grey trace for Insufficient Data"

    def test_empty_keywords_returns_figures(self, renderer, full_theme_dist):
        """Empty keywords dict should still return two figures without error."""
        result = renderer.module_a({}, full_theme_dist)
        assert len(result) == 2
        for fig in result:
            assert isinstance(fig, go.Figure)


# ---------------------------------------------------------------------------
# Theme distribution figure (Req 2.6)
# ---------------------------------------------------------------------------

class TestThemeDistributionFigure:
    def test_theme_dist_fig_has_traces(self, renderer, full_keywords, full_theme_dist):
        """Theme distribution figure must contain traces for both tickers."""
        theme_dist_fig = renderer.module_a(full_keywords, full_theme_dist)[1]
        assert len(theme_dist_fig.data) == len(TICKERS)

    def test_theme_dist_fig_title(self, renderer, full_keywords, full_theme_dist):
        """Theme distribution figure should have a descriptive title."""
        theme_dist_fig = renderer.module_a(full_keywords, full_theme_dist)[1]
        assert theme_dist_fig.layout.title.text is not None
        assert len(theme_dist_fig.layout.title.text) > 0

    def test_theme_dist_percentages_sum_to_100(self, renderer, full_keywords, full_theme_dist):
        """Each ticker's bar values should sum to ~100%."""
        theme_dist_fig = renderer.module_a(full_keywords, full_theme_dist)[1]
        for trace in theme_dist_fig.data:
            total = sum(trace.y)
            assert abs(total - 100.0) < 0.1, (
                f"Ticker {trace.name} percentages sum to {total}, expected ~100"
            )

    def test_theme_dist_fig_is_grouped_bar(self, renderer, full_keywords, full_theme_dist):
        """Theme distribution figure must use grouped bar mode."""
        theme_dist_fig = renderer.module_a(full_keywords, full_theme_dist)[1]
        assert theme_dist_fig.layout.barmode == "group"

    def test_theme_dist_fig_has_axis_labels(self, renderer, full_keywords, full_theme_dist):
        """Theme distribution figure must have x and y axis labels."""
        theme_dist_fig = renderer.module_a(full_keywords, full_theme_dist)[1]
        assert theme_dist_fig.layout.xaxis.title.text is not None
        assert theme_dist_fig.layout.yaxis.title.text is not None

    def test_theme_dist_fig_has_hovertemplate(self, renderer, full_keywords, full_theme_dist):
        """Each trace in theme distribution figure must have a hovertemplate."""
        theme_dist_fig = renderer.module_a(full_keywords, full_theme_dist)[1]
        for trace in theme_dist_fig.data:
            assert trace.hovertemplate is not None

    def test_theme_dist_ticker_names_in_traces(self, renderer, full_keywords, full_theme_dist):
        """Each trace should be named after its ticker."""
        theme_dist_fig = renderer.module_a(full_keywords, full_theme_dist)[1]
        trace_names = {trace.name for trace in theme_dist_fig.data}
        for ticker in TICKERS:
            assert ticker in trace_names, f"Ticker {ticker} not found in trace names"

    def test_theme_dist_empty_dist_returns_figure(self, renderer, full_keywords):
        """Empty theme_dist should return a valid figure without error."""
        result = renderer.module_a(full_keywords, {})
        assert isinstance(result[1], go.Figure)

    def test_theme_dist_zero_count_handled(self, renderer, full_keywords):
        """A ticker with all-zero counts should not cause division by zero."""
        zero_dist = {
            "1072.HK": {"Policy": 0, "Earnings": 0},
            "601012.SH": {"Policy": 5, "Earnings": 10},
        }
        result = renderer.module_a(full_keywords, zero_dist)
        assert isinstance(result[1], go.Figure)
