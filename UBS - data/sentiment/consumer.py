"""Event-driven sentiment consumer: subscribes to 'document_written' events and scores documents."""

from __future__ import annotations

from typing import Literal

from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from models import SentimentRequest, SentimentResult
from sentiment.analyser import SentimentAnalyser
from store.db_models import FilingRow, NewsArticleRow


class SentimentConsumer:
    def __init__(self, analyser: SentimentAnalyser, engine: Engine) -> None:
        self._analyser = analyser
        self._engine = engine

    def process(self, document_id: str, document_type: Literal["filing", "news"]) -> SentimentResult:
        """Score a document and persist the SentimentResult to the DB."""
        with Session(self._engine) as session:
            if document_type == "filing":
                row = session.get(FilingRow, document_id)
                text = row.full_text if row is not None else None
            else:
                row = session.get(NewsArticleRow, document_id)
                text = row.body_text if row is not None else None

            if row is None:
                raise ValueError(f"Document {document_id} not found")

            request = SentimentRequest(
                document_id=document_id,
                document_type=document_type,
                text=text or "",
                model_version=self._analyser.model_version,
            )
            result = self._analyser.score(request)

            existing = list(row.sentiment or [])
            existing.append(result.model_dump())
            row.sentiment = existing
            session.commit()

        return result


class DocumentEventBus:
    """Minimal synchronous event bus for 'document_written' events."""

    def __init__(self, consumer: SentimentConsumer) -> None:
        self._consumer = consumer

    def emit(self, document_id: str, document_type: str) -> SentimentResult:
        return self._consumer.process(document_id, document_type)
