"""Re-score job: re-scores all stored documents with a new model version."""

from __future__ import annotations

from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from sentiment.consumer import SentimentConsumer
from store.db_models import FilingRow, NewsArticleRow


class RescoreJob:
    def __init__(self, consumer: SentimentConsumer, engine: Engine) -> None:
        self._consumer = consumer
        self._engine = engine

    def run(self, new_model_version: str) -> dict:
        """Re-score all filings and news articles with the new model version.

        Returns: {"filings_rescored": int, "news_rescored": int}
        """
        self._consumer._analyser.model_version = new_model_version

        with Session(self._engine) as session:
            filing_ids = [row.filing_id for row in session.execute(select(FilingRow)).scalars()]
            news_ids = [row.article_id for row in session.execute(select(NewsArticleRow)).scalars()]

        for fid in filing_ids:
            self._consumer.process(fid, "filing")

        for nid in news_ids:
            self._consumer.process(nid, "news")

        return {"filings_rescored": len(filing_ids), "news_rescored": len(news_ids)}
