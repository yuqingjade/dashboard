"""Tests for SentimentConsumer and DocumentEventBus."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from models import EntityScore, SentimentResult
from sentiment.consumer import DocumentEventBus, SentimentConsumer
from store.database import Base
from store.db_models import FilingRow, NewsArticleRow


@pytest.fixture()
def engine():
    eng = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(eng)
    yield eng
    Base.metadata.drop_all(eng)


def _make_analyser(score: float = 0.5) -> MagicMock:
    analyser = MagicMock()
    analyser.model_version = "finbert-v1"
    analyser.score.return_value = SentimentResult(
        document_id="",
        document_type="filing",
        overall_score=score,
        entity_scores=[],
        model_version="finbert-v1",
        scored_at=1000,
    )
    return analyser


def test_process_filing_scores_and_persists(engine):
    with Session(engine) as session:
        session.add(FilingRow(
            filing_id="f1",
            source_url="http://example.com/f1",
            publication_ts=1000,
            stock_code="AAPL",
            filing_type="10-K",
            title="Annual Report",
            full_text="Revenue grew significantly.",
        ))
        session.commit()

    analyser = _make_analyser(0.8)
    consumer = SentimentConsumer(analyser, engine)
    result = consumer.process("f1", "filing")

    assert result.overall_score == 0.8
    analyser.score.assert_called_once()

    with Session(engine) as session:
        row = session.get(FilingRow, "f1")
        assert row.sentiment is not None
        assert len(row.sentiment) == 1
        assert row.sentiment[0]["overall_score"] == 0.8


def test_process_news_scores_and_persists(engine):
    with Session(engine) as session:
        session.add(NewsArticleRow(
            article_id="n1",
            source_name="Reuters",
            headline="Markets rally",
            publication_ts=2000,
            body_text="Stocks surged on positive data.",
            ticker_tags=["AAPL"],
        ))
        session.commit()

    analyser = _make_analyser(0.6)
    analyser.score.return_value = SentimentResult(
        document_id="n1",
        document_type="news",
        overall_score=0.6,
        entity_scores=[],
        model_version="finbert-v1",
        scored_at=2000,
    )
    consumer = SentimentConsumer(analyser, engine)
    result = consumer.process("n1", "news")

    assert result.overall_score == 0.6

    with Session(engine) as session:
        row = session.get(NewsArticleRow, "n1")
        assert row.sentiment is not None
        assert len(row.sentiment) == 1
        assert row.sentiment[0]["overall_score"] == 0.6


def test_process_missing_document_raises(engine):
    analyser = _make_analyser()
    consumer = SentimentConsumer(analyser, engine)

    with pytest.raises(ValueError, match="Document missing-id not found"):
        consumer.process("missing-id", "filing")


def test_event_bus_emit_calls_process(engine):
    with Session(engine) as session:
        session.add(FilingRow(
            filing_id="f2",
            source_url="http://example.com/f2",
            publication_ts=3000,
            stock_code="GOOG",
            filing_type="8-K",
            title="Current Report",
            full_text="Quarterly earnings beat expectations.",
        ))
        session.commit()

    analyser = _make_analyser(0.3)
    consumer = SentimentConsumer(analyser, engine)
    bus = DocumentEventBus(consumer)

    result = bus.emit("f2", "filing")

    assert isinstance(result, SentimentResult)
    assert result.overall_score == 0.3
