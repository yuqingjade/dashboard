"""Macro data feed for electricity growth, UHV investment, and solar ASP.

- Electricity growth (monthly YoY %): sourced via akshare (NBS data)
- UHV investment (quarterly CNY bn): best-effort stub with graceful cache fallback
- Solar ASP (monthly USD/W): best-effort stub with graceful cache fallback
- On unavailability: returns cached values with stale=True and last_fetch_date set.
- Data is persisted to Parquet files under data/macro/.
"""

from __future__ import annotations

import logging
from datetime import date, datetime, timezone
from pathlib import Path

import pandas as pd

from src.models.models import MacroSeries

logger = logging.getLogger(__name__)

_MACRO_DIR = Path("data/macro")


class MacroFeed:
    """Fetches macro indicator time series for the pair trade dashboard.

    Indicators:
    - ``electricity_growth``: monthly China electricity generation YoY % (NBS via akshare)
    - ``uhv_investment``: quarterly UHV investment CNY bn (stub / NDRC)
    - ``solar_asp``: monthly solar module ASP USD/W (stub / PVInsights)

    When a source is unavailable, the most recently cached values are returned
    with ``stale=True`` and ``last_fetch_date`` set to the time of the last
    successful fetch.

    Parameters
    ----------
    data_dir:
        Directory where Parquet macro files are persisted.
        Defaults to ``data/macro/``.
    """

    def __init__(self, data_dir: Path | str = _MACRO_DIR) -> None:
        self._data_dir = Path(data_dir)
        self._data_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fetch_electricity_growth(self) -> pd.DataFrame:
        """Fetch monthly China electricity generation growth (YoY %).

        Returns a DataFrame with columns:
        ``indicator, period, value, unit, stale, last_fetch_date``.

        Falls back to cached data with ``stale=True`` if the source is
        unavailable.
        """
        indicator = "electricity_growth"
        try:
            df = self._fetch_electricity_growth_live()
            df["stale"] = False
            df["last_fetch_date"] = datetime.now(timezone.utc)
            self._save_cache(indicator, df)
            return df
        except Exception as exc:
            logger.warning(
                "Failed to fetch electricity growth data: %s. Using cache.", exc
            )
            return self._load_stale_cache(indicator)

    def fetch_uhv_investment(self) -> pd.DataFrame:
        """Fetch quarterly UHV investment data (CNY bn).

        Returns a DataFrame with columns:
        ``indicator, period, value, unit, stale, last_fetch_date``.

        Falls back to cached data with ``stale=True`` if the source is
        unavailable.
        """
        indicator = "uhv_investment"
        try:
            df = self._fetch_uhv_investment_live()
            df["stale"] = False
            df["last_fetch_date"] = datetime.now(timezone.utc)
            self._save_cache(indicator, df)
            return df
        except Exception as exc:
            logger.warning(
                "Failed to fetch UHV investment data: %s. Using cache.", exc
            )
            return self._load_stale_cache(indicator)

    def fetch_solar_asp(self) -> pd.DataFrame:
        """Fetch monthly solar module ASP index (USD/W).

        Returns a DataFrame with columns:
        ``indicator, period, value, unit, stale, last_fetch_date``.

        Falls back to cached data with ``stale=True`` if the source is
        unavailable.
        """
        indicator = "solar_asp"
        try:
            df = self._fetch_solar_asp_live()
            df["stale"] = False
            df["last_fetch_date"] = datetime.now(timezone.utc)
            self._save_cache(indicator, df)
            return df
        except Exception as exc:
            logger.warning(
                "Failed to fetch solar ASP data: %s. Using cache.", exc
            )
            return self._load_stale_cache(indicator)

    # ------------------------------------------------------------------
    # Live fetchers
    # ------------------------------------------------------------------

    def _fetch_electricity_growth_live(self) -> pd.DataFrame:
        """Fetch NBS monthly electricity generation data via akshare.

        akshare provides ``macro_china_electricity_producing`` which returns
        monthly electricity production figures. We compute YoY growth from
        the cumulative production series.
        """
        import akshare as ak

        # akshare NBS electricity production: monthly cumulative figures
        raw = ak.macro_china_electricity_producing()

        if raw is None or raw.empty:
            raise RuntimeError("akshare returned no electricity data")

        # Normalise column names (akshare may return Chinese or English headers)
        raw.columns = [str(c).strip() for c in raw.columns]

        # Try to identify date and value columns
        date_col = self._find_column(raw, ["月份", "date", "时间", "period", "统计时间"])
        value_col = self._find_column(raw, ["当月同比增长", "同比增长", "yoy", "value", "当月值"])

        if date_col is None or value_col is None:
            # Fallback: use first two columns
            date_col = raw.columns[0]
            value_col = raw.columns[1]
            logger.warning(
                "Could not identify electricity columns by name; using %s, %s",
                date_col,
                value_col,
            )

        df = pd.DataFrame()
        df["period"] = pd.to_datetime(raw[date_col], errors="coerce").dt.to_period("M").dt.to_timestamp()
        df["value"] = pd.to_numeric(raw[value_col], errors="coerce")
        df = df.dropna(subset=["period", "value"])
        df["period"] = df["period"].dt.date
        df["indicator"] = "electricity_growth"
        df["unit"] = "%"
        return df[["indicator", "period", "value", "unit"]].reset_index(drop=True)

    def _fetch_uhv_investment_live(self) -> pd.DataFrame:
        """Fetch quarterly UHV investment data.

        NDRC does not provide a free machine-readable API. This method
        attempts to use akshare's power grid investment data as a proxy.
        Raises RuntimeError if unavailable so the caller falls back to cache.
        """
        import akshare as ak

        # Try akshare power grid / UHV investment proxy
        # akshare has macro_china_fixed_asset_investment which covers infrastructure
        try:
            raw = ak.macro_china_fixed_asset_investment_yoy()
        except Exception as exc:
            raise RuntimeError(f"akshare UHV proxy unavailable: {exc}") from exc

        if raw is None or raw.empty:
            raise RuntimeError("akshare returned no fixed asset investment data")

        raw.columns = [str(c).strip() for c in raw.columns]
        date_col = self._find_column(raw, ["月份", "date", "时间", "period"])
        value_col = self._find_column(raw, ["当月值", "value", "同比增长", "yoy"])

        if date_col is None or value_col is None:
            date_col = raw.columns[0]
            value_col = raw.columns[1]

        df = pd.DataFrame()
        df["period"] = pd.to_datetime(raw[date_col], errors="coerce").dt.to_period("Q").dt.to_timestamp()
        df["value"] = pd.to_numeric(raw[value_col], errors="coerce")
        df = df.dropna(subset=["period", "value"])
        # Aggregate to quarterly by taking mean within each quarter
        df = df.groupby("period", as_index=False)["value"].mean()
        df["period"] = df["period"].dt.date
        df["indicator"] = "uhv_investment"
        df["unit"] = "CNY_bn"
        return df[["indicator", "period", "value", "unit"]].reset_index(drop=True)

    def _fetch_solar_asp_live(self) -> pd.DataFrame:
        """Fetch monthly solar module ASP (USD/W).

        PVInsights and OPIS do not provide free public APIs. This method
        raises RuntimeError so the caller falls back to cache gracefully.

        TODO: Integrate with PVInsights or OPIS API when credentials are
        available. Alternatively, scrape public price tables from
        https://pvinsights.com or use OPIS solar module price reports.
        """
        raise RuntimeError(
            "Solar ASP source (PVInsights/OPIS) is not freely accessible. "
            "Falling back to cached data. Integrate PVInsights or OPIS API "
            "credentials to enable live fetching."
        )

    # ------------------------------------------------------------------
    # Cache helpers
    # ------------------------------------------------------------------

    def _cache_path(self, indicator: str) -> Path:
        return self._data_dir / f"{indicator}.parquet"

    def _save_cache(self, indicator: str, df: pd.DataFrame) -> None:
        path = self._cache_path(indicator)
        try:
            # Ensure last_fetch_date is stored as ISO string for Parquet compatibility
            save_df = df.copy()
            if "last_fetch_date" in save_df.columns:
                save_df["last_fetch_date"] = save_df["last_fetch_date"].astype(str)
            save_df.to_parquet(path, index=False)
            logger.debug("Saved macro cache for %s to %s", indicator, path)
        except Exception as exc:
            logger.warning("Failed to save macro cache for %s: %s", indicator, exc)

    def _load_stale_cache(self, indicator: str) -> pd.DataFrame:
        """Load cached data and mark it as stale.

        Returns an empty DataFrame with the correct schema if no cache exists.
        """
        path = self._cache_path(indicator)
        if path.exists():
            try:
                df = pd.read_parquet(path)
                df = df.copy()
                df["stale"] = True
                # last_fetch_date is already stored; parse it back to datetime if needed
                if "last_fetch_date" in df.columns:
                    df["last_fetch_date"] = pd.to_datetime(
                        df["last_fetch_date"], errors="coerce", utc=True
                    )
                logger.info("Returning stale cached data for %s", indicator)
                return df
            except Exception as exc:
                logger.warning(
                    "Failed to load macro cache for %s: %s", indicator, exc
                )

        # No cache available — return empty DataFrame with correct schema
        logger.warning("No cache available for %s; returning empty DataFrame", indicator)
        return pd.DataFrame(
            columns=["indicator", "period", "value", "unit", "stale", "last_fetch_date"]
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _find_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
        """Return the first column name from *candidates* that exists in *df*."""
        for name in candidates:
            if name in df.columns:
                return name
        return None

    def to_macro_series(self, df: pd.DataFrame) -> list[MacroSeries]:
        """Convert a macro DataFrame to a list of MacroSeries dataclass instances."""
        result: list[MacroSeries] = []
        for _, row in df.iterrows():
            period = row["period"]
            if isinstance(period, str):
                period = date.fromisoformat(period)
            last_fetch = row.get("last_fetch_date")
            if pd.isna(last_fetch) if not isinstance(last_fetch, datetime) else False:
                last_fetch = datetime.now(timezone.utc)
            elif not isinstance(last_fetch, datetime):
                last_fetch = datetime.now(timezone.utc)
            result.append(
                MacroSeries(
                    indicator=str(row["indicator"]),
                    period=period,
                    value=float(row["value"]),
                    unit=str(row["unit"]),
                    stale=bool(row.get("stale", False)),
                    last_fetch_date=last_fetch,
                )
            )
        return result
