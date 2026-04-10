"""Tests for PriceFeed and MacroFeed.

Covers:
- Unit tests: test_forward_fill_flag, test_macro_staleness_warning (task 3.2)
- Property test: Property 7 — forward-fill imputation flag consistency (task 3.1)

**Validates: Requirements 4.6, 4.7**
"""

from __future__ import annotations

import math
from datetime import date, datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from src.ingestion.macro_feed import MacroFeed
from src.ingestion.price_feed import PriceFeed


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_price_df(closes: list[float | None]) -> pd.DataFrame:
    """Build a minimal price DataFrame with the given close values (None = missing)."""
    n = len(closes)
    start = date(2024, 1, 2)
    dates = [date(2024, 1, 2 + i) for i in range(n)]
    return pd.DataFrame(
        {
            "date": dates,
            "open": [c if c is not None else float("nan") for c in closes],
            "high": [c if c is not None else float("nan") for c in closes],
            "low": [c if c is not None else float("nan") for c in closes],
            "close": [c if c is not None else float("nan") for c in closes],
            "volume": [1000] * n,
            "imputed": [False] * n,
        }
    )


# ---------------------------------------------------------------------------
# Unit tests — task 3.2
# ---------------------------------------------------------------------------

class TestForwardFillFlag:
    """test_forward_fill_flag: imputed=True only on forward-filled rows."""

    def test_no_missing_values(self, tmp_path):
        feed = PriceFeed(data_dir=tmp_path)
        df = _make_price_df([10.0, 11.0, 12.0])
        result = feed._apply_forward_fill(df)
        assert list(result["imputed"]) == [False, False, False]

    def test_single_missing_in_middle(self, tmp_path):
        feed = PriceFeed(data_dir=tmp_path)
        df = _make_price_df([10.0, None, 12.0])
        result = feed._apply_forward_fill(df)
        # Row 1 was missing → forward-filled from row 0 → imputed=True
        assert result["imputed"].tolist() == [False, True, False]
        assert result["close"].tolist() == [10.0, 10.0, 12.0]

    def test_multiple_consecutive_missing(self, tmp_path):
        feed = PriceFeed(data_dir=tmp_path)
        df = _make_price_df([5.0, None, None, 8.0])
        result = feed._apply_forward_fill(df)
        assert result["imputed"].tolist() == [False, True, True, False]
        assert result["close"].tolist() == [5.0, 5.0, 5.0, 8.0]

    def test_missing_at_end(self, tmp_path):
        feed = PriceFeed(data_dir=tmp_path)
        df = _make_price_df([10.0, 11.0, None])
        result = feed._apply_forward_fill(df)
        assert result["imputed"].tolist() == [False, False, True]
        assert result["close"].iloc[-1] == 11.0

    def test_all_present_no_imputation(self, tmp_path):
        feed = PriceFeed(data_dir=tmp_path)
        df = _make_price_df([1.0, 2.0, 3.0, 4.0, 5.0])
        result = feed._apply_forward_fill(df)
        assert not result["imputed"].any()

    def test_original_data_rows_not_flagged(self, tmp_path):
        """Rows with original data must never have imputed=True."""
        feed = PriceFeed(data_dir=tmp_path)
        df = _make_price_df([10.0, None, 12.0, None, 14.0])
        result = feed._apply_forward_fill(df)
        original_mask = pd.Series([True, False, True, False, True])
        assert not result.loc[original_mask, "imputed"].any()


class TestMacroStalenessWarning:
    """test_macro_staleness_warning: stale=True and last_fetch_date set on cache fallback."""

    def test_stale_flag_set_when_source_unavailable(self, tmp_path):
        feed = MacroFeed(data_dir=tmp_path)

        # Pre-populate cache with some data
        cached_df = pd.DataFrame(
            {
                "indicator": ["electricity_growth"],
                "period": [date(2024, 1, 1)],
                "value": [5.2],
                "unit": ["%"],
                "stale": [False],
                "last_fetch_date": [str(datetime(2024, 1, 15, tzinfo=timezone.utc))],
            }
        )
        cached_df.to_parquet(tmp_path / "electricity_growth.parquet", index=False)

        # Patch the live fetcher to raise an error
        with patch.object(feed, "_fetch_electricity_growth_live", side_effect=RuntimeError("API down")):
            result = feed.fetch_electricity_growth()

        assert len(result) > 0
        assert result["stale"].all(), "All rows should be stale when falling back to cache"
        assert "last_fetch_date" in result.columns

    def test_last_fetch_date_present_in_stale_result(self, tmp_path):
        feed = MacroFeed(data_dir=tmp_path)

        cached_df = pd.DataFrame(
            {
                "indicator": ["uhv_investment"],
                "period": [date(2024, 1, 1)],
                "value": [120.5],
                "unit": ["CNY_bn"],
                "stale": [False],
                "last_fetch_date": [str(datetime(2024, 3, 1, tzinfo=timezone.utc))],
            }
        )
        cached_df.to_parquet(tmp_path / "uhv_investment.parquet", index=False)

        with patch.object(feed, "_fetch_uhv_investment_live", side_effect=RuntimeError("NDRC unavailable")):
            result = feed.fetch_uhv_investment()

        assert "last_fetch_date" in result.columns
        assert result["stale"].all()

    def test_empty_df_returned_when_no_cache(self, tmp_path):
        feed = MacroFeed(data_dir=tmp_path)

        with patch.object(feed, "_fetch_solar_asp_live", side_effect=RuntimeError("no source")):
            result = feed.fetch_solar_asp()

        # Should return empty DataFrame with correct columns, not raise
        assert isinstance(result, pd.DataFrame)
        assert "stale" in result.columns
        assert "last_fetch_date" in result.columns

    def test_fresh_fetch_sets_stale_false(self, tmp_path):
        feed = MacroFeed(data_dir=tmp_path)

        fresh_df = pd.DataFrame(
            {
                "indicator": ["electricity_growth"],
                "period": [date(2024, 1, 1)],
                "value": [6.1],
                "unit": ["%"],
            }
        )

        with patch.object(feed, "_fetch_electricity_growth_live", return_value=fresh_df):
            result = feed.fetch_electricity_growth()

        assert not result["stale"].any(), "Fresh data should have stale=False"


# ---------------------------------------------------------------------------
# Property test — task 3.1 (Property 7)
# ---------------------------------------------------------------------------

# Strategy: generate a list of optional floats representing close prices
# None represents a missing value; floats represent real data.
close_value = st.one_of(st.none(), st.floats(min_value=0.01, max_value=1000.0, allow_nan=False))


@st.composite
def price_series(draw):
    """Generate a price series with at least one non-None value at the start
    (so forward-fill has something to propagate)."""
    # First value must be present so forward-fill can work
    first = draw(st.floats(min_value=0.01, max_value=1000.0, allow_nan=False))
    rest = draw(st.lists(close_value, min_size=0, max_size=30))
    return [first] + rest


@given(closes=price_series())
@settings(max_examples=100)
def test_property7_forward_fill_imputation_flag_consistency(closes):
    """Property 7: Forward-fill imputation flag consistency.

    For any price series returned by PriceFeed._apply_forward_fill:
    - Every row where close was forward-filled SHALL have imputed=True
    - Every row where close was sourced directly SHALL have imputed=False

    **Validates: Requirements 4.6**
    """
    import tempfile
    with tempfile.TemporaryDirectory() as tmp_dir:
        feed = PriceFeed(data_dir=tmp_dir)
        df = _make_price_df(closes)

        # Track which rows were originally missing
        originally_missing = df["close"].isna().tolist()

        result = feed._apply_forward_fill(df)

        for i, (was_missing, imputed, close_val) in enumerate(
            zip(originally_missing, result["imputed"].tolist(), result["close"].tolist())
        ):
            if was_missing:
                if not math.isnan(close_val):
                    # Was filled → must be imputed=True
                    assert imputed is True or imputed == True, (
                        f"Row {i}: close was missing and got filled (close={close_val}), "
                        f"but imputed={imputed!r} (expected True)"
                    )
            else:
                # Had original data → must be imputed=False
                assert imputed is False or imputed == False, (
                    f"Row {i}: close had original data (close={close_val}), "
                    f"but imputed={imputed!r} (expected False)"
                )
