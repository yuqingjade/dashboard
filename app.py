"""Entry point for the Dongfang / LONGi Pair Trade Dashboard."""
from src.models.article_store import ArticleStore
from src.ingestion.news_scraper import NewsScraper
from src.ingestion.price_feed import PriceFeed
from src.ingestion.macro_feed import MacroFeed
from src.nlp.clustering_engine import ClusteringEngine
from src.nlp.sentiment_scorer import SentimentScorer
from src.rendering.renderer import Renderer
from src.dashboard import Dashboard

if __name__ == "__main__":
    store = ArticleStore()
    scraper = NewsScraper(store=store)
    clustering_engine = ClusteringEngine()
    sentiment_scorer = SentimentScorer()
    price_feed = PriceFeed()
    macro_feed = MacroFeed()
    renderer = Renderer()

    dashboard = Dashboard(
        store=store,
        scraper=scraper,
        clustering_engine=clustering_engine,
        sentiment_scorer=sentiment_scorer,
        price_feed=price_feed,
        macro_feed=macro_feed,
        renderer=renderer,
    )

    app = dashboard.build()
    app.run(debug=True, host="0.0.0.0", port=8050)
