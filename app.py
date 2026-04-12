"""Entry point for the Dongfang / LONGi Pair Trade Dashboard.

Data is sourced from the market-data-intelligence system (ubs - data/dev.db).
Falls back to live yfinance/akshare feeds if the store has no data yet.
"""
from src.models.article_store import ArticleStore
from src.nlp.clustering_engine import ClusteringEngine
from src.nlp.sentiment_scorer import SentimentScorer
from src.rendering.renderer import Renderer
from src.dashboard import Dashboard
from src.integration.adapters import (
    DataStorePriceFeed,
    DataStoreNewsScraper,
    DataStoreMacroFeed,
)

DB_URL = "sqlite:///./ubs - data/dev.db"

if __name__ == "__main__":
    store = ArticleStore()
    scraper = DataStoreNewsScraper(store=store, db_url=DB_URL)
    price_feed = DataStorePriceFeed(db_url=DB_URL)
    macro_feed = DataStoreMacroFeed(db_url=DB_URL)
    clustering_engine = ClusteringEngine()
    sentiment_scorer = SentimentScorer()
    renderer = Renderer()

    dashboard = Dashboard(
        store=store,
        scraper=scraper,
        clustering_engine=clustering_engine,
        sentiment_scorer=sentiment_scorer,
        price_feed=price_feed,
        macro_feed=macro_feed,
        renderer=renderer,
        lookback_days=1825,  # 5 years
    )

    app = dashboard.build()

    # Trigger an initial data refresh so the dashboard isn't empty on first load
    import threading
    threading.Thread(target=dashboard.refresh, daemon=True).start()

    app.run(debug=True, host="0.0.0.0", port=8050)
