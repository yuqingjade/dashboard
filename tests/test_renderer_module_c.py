"""Unit and property-based tests for Renderer.module_c — price, macro overlay,
volume/momentum.

Validates: Requirements 5.1–5.8
"""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import plotly.graph_objects as go
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from src.rendering.renderer import Renderer, TICKERS


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def renderer() -> Renderer:
    return Renderer()


def _make_price_df(n_days: int = 60) -> pd.DataFrame:
    """Build a minimal daily price DataFrame for both tickers."""
    rows = []
    base = date(2024, 1, 2)  # first trading day
    for i in range(n_days):
        d = base + timedelta(days=i)
        for j, ticker in enumerate(TICKERS):
            rows.append(
                {
                    "date": d,
                    "ticker": ticker,
                    "open": 10.0 + i * 0.05,
                    "high": 10.5 + i * 0.05,
                    "low": 9.5 + i * 0.05,
                    "close": 10.0 + i * 0.05 + j * 0.1,
                    "volume": 1_000_000 + i * 1000,
                    "imputed": False,
                }
            )
    return pd.DataFrame(rows)


def _make_macro_dfs() -> dict:
    """Build minimal macro DataFrames."""
    base = date(2024, 1, 1)
    elec = pd.DataFrame(
        [{"period": base + timedelta(days=30 * i), "value": 5.0 + i * 0.3} for i in range(6)]
    )
    uhv = pd.DataFrame(
        [{"period": base + timedelta(days=90 * i), "value": 50.0 + i * 5} for i in range(3)]
    )
    asp = pd.DataFrame(
        [{"period": base + timedelta(days=30 * i), "value": 0.25 - i * 0.01} for i in range(6)]
    )
    return {"electricity_growth": elec, "uhv_investment": uhv, "solar_asp": asp}


@pytest.fixture
def price_df() -> pd.DataFrame:
    return _make_price_df()


@pytest.fixture
def macro_dfs() -> dict:
    return _make_macro_dfs()


# ---------------------------------------------------------------------------
# 10.2 Unit tests — module_c return structure
# ---------------------------------------------------------------------------


class TestModuleCReturnStructure:
    def test_returns_list(self, renderer, price_df, macro_dfs):
        result = renderer.module_c(price_df, macro_dfs)
        assert isinstance(result, list)

    def test_returns_one_figure(self, renderer, price_df, macro_dfs):
        """module_c returns a single multi-panel Plotly figure."""
        result = renderer.module_c(price_df, macro_dfs)
        assert len(result) == 1

    def test_figure_is_plotly(self, renderer, price_df, macro_dfs):
        result = renderer.module_c(price_df, macro_dfs)
        assert isinstance(result[0], go.Figure)

    def test_figure_has_traces(self, renderer, price_df, macro_dfs):
        fig = renderer.module_c(price_df, macro_dfs)[0]
        assert len(fig.data) > 0

    def test_empty_price_df_returns_figure(self, renderer, macro_dfs):
        empty_price = pd.DataFrame(
            columns=["date", "ticker", "open", "high", "low", "close", "volume", "imputed"]
        )
        result = renderer.module_c(empty_price, macro_dfs)
        assert isinstance(result[0], go.Figure)

    def test_empty_macro_dfs_returns_figure(self, renderer, price_df):
        result = renderer.module_c(price_df, {})
        assert isinstance(result[0], go.Figure)


# ---------------------------------------------------------------------------
# test_indexed_price_base (Req 5.1)
# ---------------------------------------------------------------------------


class TestIndexedPriceBase:
    def test_first_day_equals_100(self, renderer, price_df):
        """Indexed_Price on the first trading day must equal exactly 100."""
        indexed = renderer._compute_indexed_price(price_df)
        for ticker in TICKERS:
            df = indexed[indexed["ticker"] == ticker].sort_values("date")
            assert not df.empty, f"No indexed price data for {ticker}"
            first_val = df.iloc[0]["indexed_price"]
            assert first_val == pytest.approx(100.0, abs=1e-9), (
                f"{ticker}: first indexed price = {first_val}, expected 100.0"
            )

    def test_subsequent_values_proportional(self, renderer, price_df):
        """Subsequent indexed prices must be proportional to the base close."""
        indexed = renderer._compute_indexed_price(price_df)
        for ticker in TICKERS:
            raw = price_df[price_df["ticker"] == ticker].sort_values("date").reset_index(drop=True)
            idx = indexed[indexed["ticker"] == ticker].sort_values("date").reset_index(drop=True)
            base_close = raw.iloc[0]["close"]
            for i in range(1, min(5, len(raw))):
                expected = raw.iloc[i]["close"] / base_close * 100.0
                actual = idx.iloc[i]["indexed_price"]
                assert actual == pytest.approx(expected, rel=1e-9), (
                    f"{ticker} row {i}: expected {expected}, got {actual}"
                )

    def test_single_row_price_df(self, renderer):
        """A single-row price series should yield indexed price = 100."""
        df = pd.DataFrame(
            [{"date": date(2024, 1, 2), "ticker": "1072.HK", "close": 42.0, "volume": 100,
              "open": 42.0, "high": 43.0, "low": 41.0, "imputed": False}]
        )
        indexed = renderer._compute_indexed_price(df)
        assert indexed.iloc[0]["indexed_price"] == pytest.approx(100.0)


# ---------------------------------------------------------------------------
# Panel content checks (Req 5.2–5.6)
# ---------------------------------------------------------------------------


class TestModuleCPanels:
    def test_indexed_price_traces_present(self, renderer, price_df, macro_dfs):
        """Top panel must contain one Scatter trace per ticker (Req 5.2)."""
        fig = renderer.module_c(price_df, macro_dfs)[0]
        scatter_names = {t.name for t in fig.data if isinstance(t, go.Scatter)}
        for ticker in TICKERS:
            assert ticker in scatter_names, f"Missing indexed price trace for {ticker}"

    def test_electricity_growth_trace_present(self, renderer, price_df, macro_dfs):
        """Top panel must contain an electricity growth secondary-y trace (Req 5.3)."""
        fig = renderer.module_c(price_df, macro_dfs)[0]
        names = {t.name for t in fig.data}
        assert "Electricity Growth YoY%" in names

    def test_uhv_investment_bar_present(self, renderer, price_df, macro_dfs):
        """Middle panel must contain a Bar trace for UHV investment (Req 5.4)."""
        fig = renderer.module_c(price_df, macro_dfs)[0]
        bar_names = {t.name for t in fig.data if isinstance(t, go.Bar)}
        assert "UHV Investment" in bar_names

    def test_solar_asp_trace_present(self, renderer, price_df, macro_dfs):
        """Lower panel must contain a Scatter trace for Solar ASP (Req 5.5)."""
        fig = renderer.module_c(price_df, macro_dfs)[0]
        names = {t.name for t in fig.data}
        assert "Solar ASP" in names

    def test_volume_ma20_traces_present(self, renderer, price_df, macro_dfs):
        """Volume/momentum panel must contain Vol MA20 traces for both tickers (Req 5.6)."""
        fig = renderer.module_c(price_df, macro_dfs)[0]
        names = {t.name for t in fig.data}
        for ticker in TICKERS:
            assert f"Vol MA20 {ticker}" in names, f"Missing Vol MA20 trace for {ticker}"

    def test_rsi_traces_present(self, renderer, price_df, macro_dfs):
        """Volume/momentum panel must contain RSI(14) traces for both tickers (Req 5.6)."""
        fig = renderer.module_c(price_df, macro_dfs)[0]
        names = {t.name for t in fig.data}
        for ticker in TICKERS:
            assert f"RSI(14) {ticker}" in names, f"Missing RSI(14) trace for {ticker}"


# ---------------------------------------------------------------------------
# Tooltip / hovertemplate checks (Req 5.7)
# ---------------------------------------------------------------------------


class TestHovertemplates:
    def test_all_traces_have_hovertemplate(self, renderer, price_df, macro_dfs):
        """Every trace must have a hovertemplate set (Req 5.7)."""
        fig = renderer.module_c(price_df, macro_dfs)[0]
        for trace in fig.data:
            assert trace.hovertemplate is not None, (
                f"Trace '{trace.name}' is missing a hovertemplate"
            )

    def test_hovertemplates_contain_date_value_series(self, renderer, price_df, macro_dfs):
        """Hovertemplates must reference date, value, and series name (Req 5.7)."""
        fig = renderer.module_c(price_df, macro_dfs)[0]
        for trace in fig.data:
            ht = trace.hovertemplate or ""
            assert "Date" in ht or "%{x}" in ht, (
                f"Trace '{trace.name}' hovertemplate missing date reference"
            )
            assert "%{y" in ht, (
                f"Trace '{trace.name}' hovertemplate missing value reference"
            )
            assert "Series" in ht or trace.name in ht, (
                f"Trace '{trace.name}' hovertemplate missing series reference"
            )


# ---------------------------------------------------------------------------
# Static export (Req 5.8)
# ---------------------------------------------------------------------------


class TestStaticExport:
    def test_export_static_does_not_raise_on_bad_path(self, renderer, price_df, macro_dfs, tmp_path):
        """export_static must not raise even if kaleido is unavailable."""
        fig = renderer.module_c(price_df, macro_dfs)[0]
        # Use a valid path; if kaleido is missing it should log a warning and return
        out_path = str(tmp_path / "module_c.png")
        # Should not raise
        renderer.export_static(fig, out_path)


# ---------------------------------------------------------------------------
# 10.1 Property test — Indexed_Price normalization (Property 4)
# **Validates: Requirements 5.1**
# ---------------------------------------------------------------------------


@st.composite
def price_series_strategy(draw):
    """Generate a random price series for a single ticker with positive closes."""
    n = draw(st.integers(min_value=1, max_value=60))
    base_date = date(2024, 1, 2)
    closes = draw(
        st.lists(
            st.floats(min_value=0.01, max_value=1000.0, allow_nan=False, allow_infinity=False),
            min_size=n,
            max_size=n,
        )
    )
    rows = []
    for i, close in enumerate(closes):
        rows.append(
            {
                "date": base_date + timedelta(days=i),
                "ticker": "1072.HK",
                "open": close,
                "high": close,
                "low": close,
                "close": close,
                "volume": 1000,
                "imputed": False,
            }
        )
    return pd.DataFrame(rows)


@given(price_df=price_series_strategy())
@settings(max_examples=100)
def test_indexed_price_normalization_property(price_df):
    """**Validates: Requirements 5.1**

    Property 4: Indexed price normalization.
    For any price series, Indexed_Price on the first trading day equals exactly
    100, and all subsequent values are proportionally scaled relative to that base.
    """
    renderer = Renderer()
    indexed = renderer._compute_indexed_price(price_df)

    df = indexed[indexed["ticker"] == "1072.HK"].sort_values("date").reset_index(drop=True)
    raw = price_df.sort_values("date").reset_index(drop=True)

    assert not df.empty, "Indexed price DataFrame must not be empty"

    # First day must equal exactly 100
    first_val = df.iloc[0]["indexed_price"]
    assert first_val == pytest.approx(100.0, abs=1e-9), (
        f"First indexed price = {first_val}, expected 100.0"
    )

    # All subsequent values must be proportionally scaled
    base_close = raw.iloc[0]["close"]
    for i in range(1, len(raw)):
        expected = raw.iloc[i]["close"] / base_close * 100.0
        actual = df.iloc[i]["indexed_price"]
        assert actual == pytest.approx(expected, rel=1e-9), (
            f"Row {i}: expected {expected}, got {actual}"
        )
