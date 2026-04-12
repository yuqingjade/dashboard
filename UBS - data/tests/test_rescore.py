"""Tests for RescoreJob."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from models import EntityScore, SentimentResult
from sentiment.consumer import SentimentConsumer
from sentiment.rescore import RescoreJob
from store.database import Base
from store.db_models import FilingRow, NewsArticleRow


def _make_engine():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    return engine


def _make_mock_analyser(model_version: str = "v1"):
    analyser = MagicMock()
    analyser.model_version = model_version

    def score(request):
        return SentimentResult(
            document_id=request.document_id,
            document_type=request.document_type,
            overall_score=0.5,
            entity_scores=[],
            model_version=analyser.model_version,
            scored_at=1000,
        )

    analyser.score.side_effect = score
    return analyser


def test_rescore_appends_new_result_preserving_old():
    engine = _make_engine()
    old_result = {
        "document_id": "f1",
        "document_type": "filing",
        "overall_score": 0.1,
        "entity_scores": [],
        "model_version": "v1",
        "scored_at": 999,
    }

    with Session(engine) as session:
        session.add(FilingRow(
            filing_id="f1",
            source_url="http://example.com/f1",
            publication_ts=1000,
            stock_code="AAPL",
            filing_type="annual",
            title="Annual Report",
            full_text="Some text",
            sentiment=[old_result],
        ))
        session.commit()

    analyser = _make_mock_analyser("v1")
    consumer = SentimentConsumer(analyser, engine)
    job = RescoreJob(consumer, engine)
    job.run("v2")

    with Session(engine) as session:
        row = session.get(FilingRow, "f1")
        assert len(row.sentiment) == 2
        versions = {r["model_version"] for r in row.sentiment}
        assert "v1" in versions
        assert "v2" in versions


def test_rescore_returns_correct_counts():
    engine = _make_engine()

    with Session(engine) as session:
        for i in range(1, 3):
            session.add(FilingRow(
                filing_id=f"f{i}",
                source_url=f"http://example.com/f{i}",
                publication_ts=1000 + i,
                stock_code="AAPL",
                filing_type="annual",
                title=f"Report {i}",
                full_text="Some text",
            ))
        session.add(NewsArticleRow(
            article_id="n1",
            source_name="Reuters",
            headline="Big news",
            publication_ts=2000,
            body_text="News body",
            ticker_tags=["AAPL"],
        ))
        session.commit()

    analyser = _make_mock_analyser("v1")
    consumer = SentimentConsumer(analyser, engine)
    job = RescoreJob(consumer, engine)
    counts = job.run("v2")

    assert counts == {"filings_rescored": 2, "news_rescored": 1}
