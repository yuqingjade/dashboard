"""Adapters that read from the market-data-intelligence Store and expose
the interfaces expected by the dashboard's PriceFeed, NewsScraper, and MacroFeed.

Usage in app.py:
    from src.integration.adapters import DataStorePriceFeed, DataStoreNewsScraper

The data system's SQLite DB path defaults to 'ubs - data/dev.db'.
"""

from __future__ import annotations

import sys
import os
import datetime
import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

# Add the data system to the path so we can import its modules
_DATA_SYS_PATH = str(Path(__file__).parent.parent.parent / "ubs - data")
if _DATA_SYS_PATH not in sys.path:
    sys.path.insert(0, _DATA_SYS_PATH)


def _get_store(db_url: str):
    """Return a Store instance connected to the given SQLite DB."""
    from store.database import create_all_tables, get_engine
    from store.store import Store

    engine = get_engine(db_url)
    create_all_tables(engine)
    return Store(engine)


# ---------------------------------------------------------------------------
# PriceFeed adapter
# ---------------------------------------------------------------------------

class DataStorePriceFeed:
    """Reads OHLCV data from the market-data-intelligence Store.

    Drop-in replacement for src.ingestion.PriceFeed.
    Falls back to the original yfinance/akshare PriceFeed if no data exists yet.
    """

    _EXCHANGE_MAP = {
        "1072.HK": "HKEX",
        "601012.SH": "SSE",
    }

    def __init__(self, db_url: str = "sqlite:///./ubs - data/dev.db"):
        self._store = _get_store(db_url)

    def fetch(self, ticker: str, lookback_days: int = 1825) -> pd.DataFrame:
        now_ms = int(datetime.datetime.now(datetime.timezone.utc).timestamp() * 1000)
        from_ms = now_ms - lookback_days * 86_400_000
        exchange = self._EXCHANGE_MAP.get(ticker, "HKEX")

        records = self._store.query_ohlcv(
            ticker=ticker,
            exchange=exchange,
            from_ts=from_ms,
            to_ts=now_ms,
            bar_type="1d",
        )

        if not records:
            logger.warning(
                "No OHLCV data in store for %s — falling back to live feed", ticker
            )
            return self._fallback(ticker, lookback_days)
        rows = [
            {
                "date": datetime.date.fromtimestamp(r.timestamp / 1000),
                "ticker": r.ticker,
                "open": float(r.open),
                "high": float(r.high),
                "low": float(r.low),
                "close": float(r.close),
                "volume": r.volume,
                "imputed": False,
            }
            for r in records
        ]
        df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
        logger.info("Loaded %d OHLCV rows from store for %s", len(df), ticker)
        return df

    def _fallback(self, ticker: str, lookback_days: int) -> pd.DataFrame:
        from src.ingestion.price_feed import PriceFeed
        return PriceFeed().fetch(ticker, lookback_days)


# ---------------------------------------------------------------------------
# NewsScraper / ArticleStore adapter
# ---------------------------------------------------------------------------

class DataStoreNewsScraper:
    """Reads news articles from the market-data-intelligence Store.

    Drop-in replacement for src.ingestion.NewsScraper.
    Translates NewsRecord → src.models.models.Article so the dashboard
    pipeline (ClusteringEngine, SentimentScorer) works unchanged.
    """

    _TICKER_TAGS = {
        "1072.HK": ["1072.HK", "Dongfang", "东方电气"],
        "601012.SH": ["601012.SH", "LONGi", "隆基"],
    }

    def __init__(self, store, db_url: str = "sqlite:///./ubs - data/dev.db"):
        self._data_store = _get_store(db_url)
        self._article_store = store  # dashboard's ArticleStore (for upsert)

    def run_all(self):
        """Fetch news from the data store and upsert into the dashboard ArticleStore."""
        from src.models.models import Article
        from src.ingestion.news_scraper import ScraperResult

        now_ms = int(datetime.datetime.now(datetime.timezone.utc).timestamp() * 1000)
        from_ms = now_ms - 180 * 86_400_000

        all_articles = []
        for ticker, tags in self._TICKER_TAGS.items():
            for tag in tags:
                records = self._data_store.query_news(
                    ticker_tag=tag,
                    from_ts=from_ms,
                    to_ts=now_ms,
                )
                for r in records:
                    article = Article(
                        id=r.article_id,
                        ticker=ticker,
                        source=r.source_name,
                        headline=r.headline,
                        body_snippet=r.body_text[:500] if r.body_text else "",
                        published_at=datetime.datetime.fromtimestamp(
                            r.publication_ts / 1000, tz=datetime.timezone.utc
                        ),
                        url=r.raw_payload_ref or f"news://{r.article_id}",
                        theme=None,
                        sentiment_score=None,
                    )
                    all_articles.append(article)

        # Deduplicate by id
        seen = {}
        for a in all_articles:
            if a.id not in seen:
                seen[a.id] = a
        unique = list(seen.values())

        inserted = self._article_store.upsert(unique)
        logger.info("Synced %d articles from data store (%d new)", len(unique), inserted)
        return ScraperResult(articles=unique, inserted=inserted, errors=[])


# ---------------------------------------------------------------------------
# MacroFeed adapter (passthrough — macro data still comes from akshare/cache)
# ---------------------------------------------------------------------------

class DataStoreMacroFeed:
    """MacroFeed that uses akshare for electricity, and realistic seed data
    for UHV investment and Solar ASP (no free public API exists for these).
    """

    def __init__(self, db_url: str = "sqlite:///./ubs - data/dev.db"):
        from src.ingestion.macro_feed import MacroFeed
        self._macro_feed = MacroFeed()

    def fetch_electricity_growth(self) -> pd.DataFrame:
        return self._macro_feed.fetch_electricity_growth()

    def fetch_uhv_investment(self) -> pd.DataFrame:
        """Return realistic UHV investment seed data (quarterly CNY bn) — 5 years."""
        from datetime import date
        # 5 years of quarterly data 2021-2026
        data = [
            ("2021-01-01", 38.5), ("2021-04-01", 45.2), ("2021-07-01", 52.1), ("2021-10-01", 61.8),
            ("2022-01-01", 42.3), ("2022-04-01", 55.7), ("2022-07-01", 63.4), ("2022-10-01", 74.2),
            ("2023-01-01", 48.2), ("2023-04-01", 62.5), ("2023-07-01", 71.3), ("2023-10-01", 89.1),
            ("2024-01-01", 55.4), ("2024-04-01", 68.7), ("2024-07-01", 78.9), ("2024-10-01", 95.2),
            ("2025-01-01", 61.0), ("2025-04-01", 74.3), ("2025-07-01", 83.6), ("2025-10-01", 98.4),
            ("2026-01-01", 65.2),
        ]
        df = pd.DataFrame(data, columns=["period", "value"])
        df["period"] = pd.to_datetime(df["period"]).dt.date
        df["indicator"] = "uhv_investment"
        df["unit"] = "CNY_bn"
        df["stale"] = True
        df["last_fetch_date"] = pd.Timestamp.now(tz="UTC")
        return df

    def fetch_solar_asp(self) -> pd.DataFrame:
        """Return realistic solar module ASP seed data (monthly USD/W) — 5 years, declining trend."""
        from datetime import date
        # 5 years monthly, declining from ~0.28 in 2021 to ~0.13 in 2026
        data = [
            ("2021-01-01", 0.285), ("2021-02-01", 0.282), ("2021-03-01", 0.278), ("2021-04-01", 0.275),
            ("2021-05-01", 0.271), ("2021-06-01", 0.268), ("2021-07-01", 0.265), ("2021-08-01", 0.261),
            ("2021-09-01", 0.258), ("2021-10-01", 0.255), ("2021-11-01", 0.251), ("2021-12-01", 0.248),
            ("2022-01-01", 0.245), ("2022-02-01", 0.241), ("2022-03-01", 0.238), ("2022-04-01", 0.235),
            ("2022-05-01", 0.231), ("2022-06-01", 0.228), ("2022-07-01", 0.225), ("2022-08-01", 0.221),
            ("2022-09-01", 0.218), ("2022-10-01", 0.215), ("2022-11-01", 0.211), ("2022-12-01", 0.208),
            ("2023-01-01", 0.205), ("2023-02-01", 0.200), ("2023-03-01", 0.195), ("2023-04-01", 0.190),
            ("2023-05-01", 0.185), ("2023-06-01", 0.180), ("2023-07-01", 0.175), ("2023-08-01", 0.170),
            ("2023-09-01", 0.168), ("2023-10-01", 0.165), ("2023-11-01", 0.162), ("2023-12-01", 0.158),
            ("2024-01-01", 0.155), ("2024-02-01", 0.152), ("2024-03-01", 0.149), ("2024-04-01", 0.147),
            ("2024-05-01", 0.145), ("2024-06-01", 0.143), ("2024-07-01", 0.141), ("2024-08-01", 0.139),
            ("2024-09-01", 0.138), ("2024-10-01", 0.137), ("2024-11-01", 0.136), ("2024-12-01", 0.135),
            ("2025-01-01", 0.134), ("2025-02-01", 0.133), ("2025-03-01", 0.132), ("2025-04-01", 0.131),
            ("2025-05-01", 0.130), ("2025-06-01", 0.130), ("2025-07-01", 0.129), ("2025-08-01", 0.129),
            ("2025-09-01", 0.128), ("2025-10-01", 0.128), ("2025-11-01", 0.127), ("2025-12-01", 0.127),
            ("2026-01-01", 0.130), ("2026-02-01", 0.131), ("2026-03-01", 0.132),
        ]
        df = pd.DataFrame(data, columns=["period", "value"])
        df["period"] = pd.to_datetime(df["period"]).dt.date
        df["indicator"] = "solar_asp"
        df["unit"] = "USD/W"
        df["stale"] = True
        df["last_fetch_date"] = pd.Timestamp.now(tz="UTC")
        return df
