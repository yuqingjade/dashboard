"""Integration tests for the event-driven sentiment pipeline (end-to-end)."""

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


def _mock_analyser(document_id: str, document_type: str, score: float, model_version: str = "finbert-v1") -> MagicMock:
    analyser = MagicMock()
    analyser.model_version = model_version
    analyser.score.return_value = SentimentResult(
        document_id=document_id,
        document_type=document_type,
        overall_score=score,
        entity_scores=[EntityScore(ticker="1072.HK", score=score)],
        model_version=model_version,
        scored_at=9999000,
    )
    return analyser


def test_filing_written_event_triggers_sentiment_scoring(engine):
    # 1. Insert a FilingRow
    with Session(engine) as session:
        session.add(FilingRow(
            filing_id="filing-001",
            source_url="http://example.com/filing-001",
            publication_ts=1_000_000,
            stock_code="1072.HK",
            filing_type="annual_report",
            title="Annual Report 2024",
            full_text="Revenue grew significantly in 2024.",
        ))
        session.commit()

    # 2. Mock SentimentAnalyser returning a known SentimentResult
    analyser = _mock_analyser("filing-001", "filing", 0.75)

    # 3. Create SentimentConsumer and DocumentEventBus
    consumer = SentimentConsumer(analyser, engine)
    bus = DocumentEventBus(consumer)

    # 4. Emit the event
    result = bus.emit("filing-001", "filing")

    # 5. Assert the FilingRow.sentiment column contains the SentimentResult
    with Session(engine) as session:
        row = session.get(FilingRow, "filing-001")
        assert row.sentiment is not None
        assert len(row.sentiment) == 1

        # 6. Assert correct model_version and overall_score
        entry = row.sentiment[0]
        assert entry["model_version"] == "finbert-v1"
        assert entry["overall_score"] == 0.75
        assert entry["document_id"] == "filing-001"


def test_news_written_event_triggers_sentiment_scoring(engine):
    # 1. Insert a NewsArticleRow
    with Session(engine) as session:
        session.add(NewsArticleRow(
            article_id="news-001",
            source_name="Reuters",
            headline="Markets rally on strong earnings",
            publication_ts=2_000_000,
            body_text="Stocks surged as earnings beat expectations.",
            ticker_tags=["1072.HK"],
        ))
        session.commit()

    # 2. Mock SentimentAnalyser returning a known SentimentResult
    analyser = _mock_analyser("news-001", "news", 0.65)

    # 3. Create SentimentConsumer and DocumentEventBus
    consumer = SentimentConsumer(analyser, engine)
    bus = DocumentEventBus(consumer)

    # 4. Emit the event
    result = bus.emit("news-001", "news")

    # 5. Assert the NewsArticleRow.sentiment column contains the SentimentResult
    with Session(engine) as session:
        row = session.get(NewsArticleRow, "news-001")
        assert row.sentiment is not None
        assert len(row.sentiment) == 1

        # 6. Assert correct model_version and overall_score
        entry = row.sentiment[0]
        assert entry["model_version"] == "finbert-v1"
        assert entry["overall_score"] == 0.65
        assert entry["document_id"] == "news-001"


def test_multiple_events_append_sentiment_results(engine):
    # 1. Insert a FilingRow
    with Session(engine) as session:
        session.add(FilingRow(
            filing_id="filing-002",
            source_url="http://example.com/filing-002",
            publication_ts=3_000_000,
            stock_code="601012.SH",
            filing_type="interim_report",
            title="Interim Report 2024",
            full_text="Interim results show steady growth.",
        ))
        session.commit()

    analyser = MagicMock()
    analyser.model_version = "finbert-v1"
    # Return different scores on successive calls
    analyser.score.side_effect = [
        SentimentResult(
            document_id="filing-002",
            document_type="filing",
            overall_score=0.4,
            entity_scores=[],
            model_version="finbert-v1",
            scored_at=1000,
        ),
        SentimentResult(
            document_id="filing-002",
            document_type="filing",
            overall_score=0.6,
            entity_scores=[],
            model_version="finbert-v1",
            scored_at=2000,
        ),
    ]

    consumer = SentimentConsumer(analyser, engine)
    bus = DocumentEventBus(consumer)

    # 2. Emit two events for the same filing
    bus.emit("filing-002", "filing")
    bus.emit("filing-002", "filing")

    # 3. Assert FilingRow.sentiment has 2 entries
    with Session(engine) as session:
        row = session.get(FilingRow, "filing-002")
        assert row.sentiment is not None
        assert len(row.sentiment) == 2
        assert row.sentiment[0]["overall_score"] == 0.4
        assert row.sentiment[1]["overall_score"] == 0.6
