"""Run the real data collection pipeline.

Collects OHLCV (yfinance + akshare) and news (Google News RSS + Gemini) into dev.db.
"""

from __future__ import annotations

import logging
import os
import sys
import time

# Load .env file if present
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # dotenv not installed, rely on environment variables

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
)
logger = logging.getLogger("run_pipeline")

from store.database import create_all_tables, get_engine
from store.store import Store
from collector.real_collectors import RealOHLCVCollector, RealNewsCollector
from collector.gemini_news_collector import GeminiNewsCollector

DB_URL = "sqlite:///./dev.db"
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")


def main() -> None:
    logger.info("Starting pipeline — connecting to %s", DB_URL)
    engine = get_engine(DB_URL)
    create_all_tables(engine)
    store = Store(engine)

    ohlcv_collector = RealOHLCVCollector(store)
    news_collector = RealNewsCollector(store)
    gemini_collector = GeminiNewsCollector(store, GEMINI_API_KEY) if GEMINI_API_KEY else None

    # Initial backfill
    logger.info("Running initial OHLCV backfill (180 days)...")
    ohlcv_collector.collect(lookback_days=180)

    logger.info("Running initial news backfill (Google News, 90 days)...")
    news_collector.collect(lookback_days=90)

    if gemini_collector:
        logger.info("Generating Gemini news articles...")
        gemini_collector.collect()
    else:
        logger.warning("GEMINI_API_KEY not set — skipping Gemini news generation")

    import sqlite3
    c = sqlite3.connect("dev.db")
    ohlcv_count = c.execute("SELECT COUNT(*) FROM ohlcv").fetchone()[0]
    news_count = c.execute("SELECT COUNT(*) FROM news_articles").fetchone()[0]
    logger.info("DB state — OHLCV: %d rows, News: %d articles", ohlcv_count, news_count)

    logger.info("Initial collection done. Refreshing every 60 seconds. Ctrl+C to stop.")

    try:
        while True:
            time.sleep(60)
            logger.info("Refreshing OHLCV...")
            ohlcv_collector.collect(lookback_days=2)
            logger.info("Refreshing news...")
            news_collector.collect(lookback_days=1)
    except KeyboardInterrupt:
        logger.info("Pipeline stopped.")
        sys.exit(0)


if __name__ == "__main__":
    main()
