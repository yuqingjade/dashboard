"""Price feed for fetching daily OHLCV data for 1072.HK and 601012.SH.

- 1072.HK: sourced via yfinance (Yahoo Finance / HKEX-compatible)
- 601012.SH: sourced via akshare (A-share compatible)
- Missing close values are forward-filled; imputed rows are flagged with imputed=True.
- Data is persisted to Parquet files under data/prices/.
"""

from __future__ import annotations

import logging
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

_PRICES_DIR = Path("data/prices")

# Supported tickers and their data sources
_HK_TICKER = "1072.HK"
_SH_TICKER = "601012.SH"


class PriceFeed:
    """Fetches daily OHLCV data for 1072.HK and 601012.SH.

    Parameters
    ----------
    data_dir:
        Directory where Parquet price files are persisted.
        Defaults to ``data/prices/``.
    """

    def __init__(self, data_dir: Path | str = _PRICES_DIR) -> None:
        self._data_dir = Path(data_dir)
        self._data_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fetch(self, ticker: str, lookback_days: int = 180) -> pd.DataFrame:
        """Fetch daily OHLCV data for *ticker* over the last *lookback_days* days.

        Columns returned: date, open, high, low, close, volume, imputed (bool).

        Missing close values are forward-filled from the previous available
        close. Rows that were filled this way have ``imputed=True``; rows
        with original provider data have ``imputed=False``.

        The result is persisted to ``data/prices/<ticker>.parquet``.

        Parameters
        ----------
        ticker:
            Ticker symbol: ``"1072.HK"`` or ``"601012.SH"``.
        lookback_days:
            Number of calendar days to look back from today.

        Returns
        -------
        pd.DataFrame
            DataFrame with columns: date, open, high, low, close, volume, imputed.
        """
        end_date = date.today()
        start_date = end_date - timedelta(days=lookback_days)

        try:
            if ticker == _HK_TICKER:
                df = self._fetch_hk(ticker, start_date, end_date)
            elif ticker == _SH_TICKER:
                df = self._fetch_sh(ticker, start_date, end_date)
            else:
                raise ValueError(f"Unsupported ticker: {ticker!r}")
        except Exception as exc:
            logger.warning(
                "Price fetch failed for %s, falling back to cache: %s",
                ticker,
                exc,
            )
            cached = self._load_cache(ticker)
            if cached is not None:
                logger.info("Returning cached price data for %s", ticker)
                return cached
            raise

        df = self._apply_forward_fill(df)
        self._save_cache(ticker, df)
        return df

    # ------------------------------------------------------------------
    # Source-specific fetchers
    # ------------------------------------------------------------------

    def _fetch_hk(self, ticker: str, start: date, end: date) -> pd.DataFrame:
        """Fetch 1072.HK via yfinance."""
        import yfinance as yf

        yf_ticker = yf.Ticker(ticker)
        raw = yf_ticker.history(
            start=start.isoformat(),
            end=(end + timedelta(days=1)).isoformat(),  # yfinance end is exclusive
            auto_adjust=False,
        )

        if raw.empty:
            raise RuntimeError(f"yfinance returned no data for {ticker}")

        raw = raw.reset_index()
        # yfinance column names vary; normalise
        raw.columns = [c.lower() for c in raw.columns]

        # 'date' column may be a DatetimeTZDtype — convert to plain date
        if "date" in raw.columns:
            raw["date"] = pd.to_datetime(raw["date"]).dt.date
        else:
            raise KeyError(f"No 'date' column in yfinance output for {ticker}")

        df = raw[["date", "open", "high", "low", "close", "volume"]].copy()
        df["imputed"] = False
        return df.reset_index(drop=True)

    def _fetch_sh(self, ticker: str, start: date, end: date) -> pd.DataFrame:
        """Fetch 601012.SH via akshare."""
        import akshare as ak

        # akshare uses the symbol without the exchange suffix for A-shares
        symbol = ticker.split(".")[0]  # "601012"

        raw = ak.stock_zh_a_hist(
            symbol=symbol,
            period="daily",
            start_date=start.strftime("%Y%m%d"),
            end_date=end.strftime("%Y%m%d"),
            adjust="",  # unadjusted; use "qfq" for forward-adjusted
        )

        if raw is None or raw.empty:
            raise RuntimeError(f"akshare returned no data for {ticker}")

        # akshare column names are in Chinese; map to English
        col_map = {
            "日期": "date",
            "开盘": "open",
            "最高": "high",
            "最低": "low",
            "收盘": "close",
            "成交量": "volume",
        }
        raw = raw.rename(columns=col_map)

        # Keep only the columns we need (some akshare versions return extras)
        available = [c for c in ["date", "open", "high", "low", "close", "volume"] if c in raw.columns]
        df = raw[available].copy()

        # Ensure date is a Python date object
        df["date"] = pd.to_datetime(df["date"]).dt.date

        # Add any missing columns with NaN so forward-fill logic works uniformly
        for col in ["open", "high", "low", "close", "volume"]:
            if col not in df.columns:
                df[col] = float("nan")

        df["imputed"] = False
        return df.reset_index(drop=True)

    # ------------------------------------------------------------------
    # Forward-fill logic
    # ------------------------------------------------------------------

    def _apply_forward_fill(self, df: pd.DataFrame) -> pd.DataFrame:
        """Forward-fill missing close values and mark imputed rows.

        Only rows where ``close`` was NaN (missing) before filling will
        have ``imputed=True``. Rows with original data keep ``imputed=False``.
        """
        df = df.copy()

        # Identify rows that are missing close BEFORE filling
        missing_close_mask = df["close"].isna()

        # Forward-fill close only
        df["close"] = df["close"].ffill()

        # Mark rows that were filled
        df["imputed"] = missing_close_mask & df["close"].notna()

        # Also forward-fill open/high/low for completeness, but imputed flag
        # is driven solely by close (per spec)
        for col in ["open", "high", "low"]:
            df[col] = df[col].ffill()

        # Volume: fill with 0 for imputed rows (no trading occurred)
        df.loc[missing_close_mask, "volume"] = df.loc[missing_close_mask, "volume"].fillna(0)

        return df

    # ------------------------------------------------------------------
    # Cache helpers
    # ------------------------------------------------------------------

    def _cache_path(self, ticker: str) -> Path:
        safe_name = ticker.replace(".", "_")
        return self._data_dir / f"{safe_name}.parquet"

    def _save_cache(self, ticker: str, df: pd.DataFrame) -> None:
        path = self._cache_path(ticker)
        try:
            df.to_parquet(path, index=False)
            logger.debug("Saved price cache for %s to %s", ticker, path)
        except Exception as exc:
            logger.warning("Failed to save price cache for %s: %s", ticker, exc)

    def _load_cache(self, ticker: str) -> pd.DataFrame | None:
        path = self._cache_path(ticker)
        if not path.exists():
            return None
        try:
            df = pd.read_parquet(path)
            logger.debug("Loaded price cache for %s from %s", ticker, path)
            return df
        except Exception as exc:
            logger.warning("Failed to load price cache for %s: %s", ticker, exc)
            return None
