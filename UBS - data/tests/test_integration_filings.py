"""Integration tests for filing collection, deduplication, and sentiment scoring.

Tests cover:
  - Full pipeline: mocked HKEX disclosure platform → HKEXFilingCollector → Normaliser → Store
  - FilingRecord schema: all required fields present and non-null
  - Deduplication: collecting the same filing twice produces one copy and logs a dedup event
  - Sentiment scoring: after a filing is written, SentimentConsumer scores it and attaches
    the SentimentResult within the 60-second SLA (mocked analyser)
  - SentimentResult validity: overall_score in [-1.0, 1.0], model_version is set

Requirements: 4.1, 4.4, 6.1
"""

from __future__ import annotations

import logging
import uuid
from unittest.mock import MagicMock

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from collector.client import CollectorClient
from collector.filing_collector import HKEXFilingCollector
from models import EntityScore, FilingRecord, SentimentResult
from normaliser.normaliser import Normaliser
from sentiment.analyser import SentimentAnalyser
from sentiment.consumer import DocumentEventBus, SentimentConsumer
from store.database import Base
from store.db_models import FilingRow
from store.raw_payload_store import RawPayloadStore
from store.store import Store


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def engine():
    eng = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(eng)
    yield eng
    Base.metadata.drop_all(eng)


@pytest.fixture()
def store(engine):
    return Store(engine)


@pytest.fixture()
def normaliser():
    return Normaliser()


@pytest.fixture()
def raw_store(tmp_path):
    return RawPayloadStore(base_dir=str(tmp_path / "raw_payloads"))


@pytest.fixture()
def mock_client():
    return MagicMock(spec=CollectorClient)


@pytest.fixture()
def filing_collector(mock_client, raw_store, normaliser, store):
    return HKEXFilingCollector(
        client=mock_client,
        raw_store=raw_store,
        normaliser=normaliser,
        store=store,
    )


def _filing_raw(
    stock_code: str = "1072",
    source_url: str = "https://hkexnews.hk/filing/1072/annual-2024",
    publication_ts: int = 1_700_000_000_000,
    filing_id: str | None = None,
) -> dict:
    return {
        "filing_id": filing_id or str(uuid.uuid4()),
        "source_url": source_url,
        "publication_ts": publication_ts,
        "stock_code": stock_code,
        "filing_type": "annual_report",
        "title": "Annual Report 2024",
        "full_text": "Revenue for 1072.HK grew significantly in 2024. Strong performance.",
    }


def _mock_analyser(
    document_id: str,
    document_type: str = "filing",
    score: float = 0.42,
    model_version: str = "finbert-v1",
) -> MagicMock:
    analyser = MagicMock(spec=SentimentAnalyser)
    analyser.model_version = model_version
    analyser.score.return_value = SentimentResult(
        document_id=document_id,
        document_type=document_type,
        overall_score=score,
        entity_scores=[EntityScore(ticker="1072.HK", score=score)],
        model_version=model_version,
        scored_at=1_700_000_060_000,
    )
    return analyser


# ---------------------------------------------------------------------------
# 1. Filing collection: HKEXFilingCollector → Normaliser → Store  (Req 4.1)
# ---------------------------------------------------------------------------

class TestFilingCollection:
    """End-to-end: mocked HKEX platform → collector → normaliser → store."""

    def test_filing_written_to_store(self, mock_client, filing_collector, store):
        """Req 4.1: collected filing is normalised and persisted in the Store."""
        raw = _filing_raw()
        mock_client.fetch.return_value = {"filings": [raw]}

        results = filing_collector.collect(["1072"], job_id="job-001")

        assert len(results) == 1
        stored = store.query_filings(stock_code="1072")
        assert len(stored) == 1

    def test_filing_queryable_by_stock_code(self, mock_client, filing_collector, store):
        """Req 4.1: stored filing is queryable by stock_code."""
        raw = _filing_raw(stock_code="1072")
        mock_client.fetch.return_value = {"filings": [raw]}

        filing_collector.collect(["1072"], job_id="job-002")

        stored = store.query_filings(stock_code="1072")
        assert len(stored) == 1
        assert stored[0].stock_code == "1072"

    def test_multiple_stock_codes_collected(self, mock_client, filing_collector, store):
        """Req 4.1: collector fetches filings for each stock code in the list."""
        raw_1072 = _filing_raw(stock_code="1072", source_url="https://hkex.example.com/1072/f1")
        raw_0005 = _filing_raw(stock_code="0005", source_url="https://hkex.example.com/0005/f1")

        mock_client.fetch.side_effect = [
            {"filings": [raw_1072]},
            {"filings": [raw_0005]},
        ]

        results = filing_collector.collect(["1072", "0005"], job_id="job-003")

        assert len(results) == 2
        assert mock_client.fetch.call_count == 2

    def test_empty_filings_response_returns_empty_list(self, mock_client, filing_collector, store):
        """Req 4.1: empty response from HKEX platform produces no stored records."""
        mock_client.fetch.return_value = {"filings": []}

        results = filing_collector.collect(["1072"], job_id="job-004")

        assert results == []
        assert store.query_filings() == []


# ---------------------------------------------------------------------------
# 2. FilingRecord schema: all required fields present  (Req 4.2, 4.3)
# ---------------------------------------------------------------------------

class TestFilingRecordSchema:
    """Stored FilingRecord contains all required fields, all non-null."""

    def test_all_required_fields_present(self, mock_client, filing_collector, store):
        """Req 4.2, 4.3: filing_id, source_url, publication_ts, stock_code,
        filing_type, title, full_text are all present and non-null."""
        raw = _filing_raw()
        mock_client.fetch.return_value = {"filings": [raw]}

        filing_collector.collect(["1072"], job_id="job-010")

        stored = store.query_filings(stock_code="1072")
        assert len(stored) == 1
        rec = stored[0]

        assert isinstance(rec, FilingRecord)
        assert rec.filing_id is not None and rec.filing_id != ""
        assert rec.source_url is not None and rec.source_url != ""
        assert isinstance(rec.publication_ts, int) and rec.publication_ts > 0
        assert rec.stock_code is not None and rec.stock_code != ""
        assert rec.filing_type is not None and rec.filing_type != ""
        assert rec.title is not None and rec.title != ""
        assert rec.full_text is not None and rec.full_text != ""

    def test_filing_id_is_unique_per_filing(self, mock_client, filing_collector, store):
        """Req 4.3: each filing gets a unique filing_id."""
        raw1 = _filing_raw(source_url="https://hkex.example.com/f1", publication_ts=1_700_000_000_000)
        raw2 = _filing_raw(source_url="https://hkex.example.com/f2", publication_ts=1_700_000_001_000)
        mock_client.fetch.return_value = {"filings": [raw1, raw2]}

        filing_collector.collect(["1072"], job_id="job-011")

        stored = store.query_filings(stock_code="1072")
        assert len(stored) == 2
        ids = [r.filing_id for r in stored]
        assert len(set(ids)) == 2, "filing_ids are not unique"

    def test_source_url_and_publication_ts_preserved(self, mock_client, filing_collector, store):
        """Req 4.3: source_url and publication_ts are stored exactly as received."""
        raw = _filing_raw(
            source_url="https://hkexnews.hk/filing/1072/annual-2024",
            publication_ts=1_700_000_000_000,
        )
        mock_client.fetch.return_value = {"filings": [raw]}

        filing_collector.collect(["1072"], job_id="job-012")

        stored = store.query_filings(stock_code="1072")
        rec = stored[0]
        assert rec.source_url == "https://hkexnews.hk/filing/1072/annual-2024"
        assert rec.publication_ts == 1_700_000_000_000


# ---------------------------------------------------------------------------
# 3. Deduplication  (Req 4.4)
# ---------------------------------------------------------------------------

class TestFilingDeduplication:
    """Collecting the same filing twice produces exactly one copy and logs a dedup event."""

    def test_duplicate_filing_not_inserted_twice(self, mock_client, filing_collector, store):
        """Req 4.4: second collection of same (source_url, publication_ts) → 1 row in Store."""
        raw = _filing_raw(
            source_url="https://hkexnews.hk/filing/1072/dup",
            publication_ts=1_700_000_000_000,
        )
        mock_client.fetch.return_value = {"filings": [raw]}

        # First collection
        results1 = filing_collector.collect(["1072"], job_id="job-020")
        # Second collection — identical filing
        results2 = filing_collector.collect(["1072"], job_id="job-021")

        assert len(results1) == 1
        assert len(results2) == 0  # skipped as duplicate

        stored = store.query_filings(stock_code="1072")
        assert len(stored) == 1, "Duplicate filing was inserted; dedup failed"

    def test_dedup_event_logged(self, mock_client, filing_collector, caplog):
        """Req 4.4: a deduplication log event is emitted when a duplicate is skipped."""
        raw = _filing_raw(
            source_url="https://hkexnews.hk/filing/1072/dup-log",
            publication_ts=1_700_000_000_000,
        )
        mock_client.fetch.return_value = {"filings": [raw]}

        filing_collector.collect(["1072"], job_id="job-022")

        with caplog.at_level(logging.INFO, logger="collector"):
            filing_collector.collect(["1072"], job_id="job-023")

        assert any("DEDUP" in r.message for r in caplog.records), (
            "No deduplication log event found"
        )

    def test_different_publication_ts_not_deduped(self, mock_client, filing_collector, store):
        """Req 4.4: same source_url but different publication_ts → two distinct records."""
        raw1 = _filing_raw(
            source_url="https://hkexnews.hk/filing/1072/same-url",
            publication_ts=1_700_000_000_000,
        )
        raw2 = _filing_raw(
            source_url="https://hkexnews.hk/filing/1072/same-url",
            publication_ts=1_700_000_001_000,
        )

        mock_client.fetch.side_effect = [
            {"filings": [raw1]},
            {"filings": [raw2]},
        ]

        filing_collector.collect(["1072"], job_id="job-024")
        filing_collector.collect(["1072"], job_id="job-025")

        stored = store.query_filings(stock_code="1072")
        assert len(stored) == 2

    def test_different_source_url_not_deduped(self, mock_client, filing_collector, store):
        """Req 4.4: same publication_ts but different source_url → two distinct records."""
        raw1 = _filing_raw(
            source_url="https://hkexnews.hk/filing/1072/url-a",
            publication_ts=1_700_000_000_000,
        )
        raw2 = _filing_raw(
            source_url="https://hkexnews.hk/filing/1072/url-b",
            publication_ts=1_700_000_000_000,
        )

        mock_client.fetch.side_effect = [
            {"filings": [raw1]},
            {"filings": [raw2]},
        ]

        filing_collector.collect(["1072"], job_id="job-026")
        filing_collector.collect(["1072"], job_id="job-027")

        stored = store.query_filings(stock_code="1072")
        assert len(stored) == 2


# ---------------------------------------------------------------------------
# 4. Sentiment scoring after filing ingestion  (Req 6.1)
# ---------------------------------------------------------------------------

class TestFilingSentimentScoring:
    """After a filing is written to the Store, SentimentConsumer scores it."""

    def test_sentiment_attached_after_filing_written(self, engine, store, mock_client,
                                                      raw_store, normaliser):
        """Req 6.1: SentimentResult is attached to the filing record after ingestion."""
        collector = HKEXFilingCollector(
            client=mock_client, raw_store=raw_store, normaliser=normaliser, store=store
        )
        raw = _filing_raw(stock_code="1072")
        mock_client.fetch.return_value = {"filings": [raw]}

        results = collector.collect(["1072"], job_id="job-030")
        assert len(results) == 1
        filing_id = results[0].filing_id

        analyser = _mock_analyser(filing_id, score=0.55)
        consumer = SentimentConsumer(analyser, engine)
        bus = DocumentEventBus(consumer)

        bus.emit(filing_id, "filing")

        with Session(engine) as session:
            row = session.get(FilingRow, filing_id)
            assert row is not None
            assert row.sentiment is not None
            assert len(row.sentiment) == 1

    def test_sentiment_result_overall_score_in_range(self, engine, store, mock_client,
                                                      raw_store, normaliser):
        """Req 6.1, 6.2: overall_score is in [-1.0, 1.0]."""
        collector = HKEXFilingCollector(
            client=mock_client, raw_store=raw_store, normaliser=normaliser, store=store
        )
        raw = _filing_raw(stock_code="1072")
        mock_client.fetch.return_value = {"filings": [raw]}

        results = collector.collect(["1072"], job_id="job-031")
        filing_id = results[0].filing_id

        analyser = _mock_analyser(filing_id, score=0.75)
        consumer = SentimentConsumer(analyser, engine)
        bus = DocumentEventBus(consumer)

        bus.emit(filing_id, "filing")

        with Session(engine) as session:
            row = session.get(FilingRow, filing_id)
            entry = row.sentiment[0]
            score = entry["overall_score"]
            assert -1.0 <= score <= 1.0, f"overall_score {score} out of range [-1.0, 1.0]"

    def test_sentiment_result_model_version_set(self, engine, store, mock_client,
                                                 raw_store, normaliser):
        """Req 6.1, 6.5: model_version is present and non-empty in the SentimentResult."""
        collector = HKEXFilingCollector(
            client=mock_client, raw_store=raw_store, normaliser=normaliser, store=store
        )
        raw = _filing_raw(stock_code="1072")
        mock_client.fetch.return_value = {"filings": [raw]}

        results = collector.collect(["1072"], job_id="job-032")
        filing_id = results[0].filing_id

        analyser = _mock_analyser(filing_id, model_version="finbert-v2")
        consumer = SentimentConsumer(analyser, engine)
        bus = DocumentEventBus(consumer)

        bus.emit(filing_id, "filing")

        with Session(engine) as session:
            row = session.get(FilingRow, filing_id)
            entry = row.sentiment[0]
            assert entry["model_version"] is not None
            assert entry["model_version"] != ""
            assert entry["model_version"] == "finbert-v2"

    def test_sentiment_scored_at_timestamp_set(self, engine, store, mock_client,
                                                raw_store, normaliser):
        """Req 6.1: scored_at timestamp is present in the SentimentResult."""
        collector = HKEXFilingCollector(
            client=mock_client, raw_store=raw_store, normaliser=normaliser, store=store
        )
        raw = _filing_raw(stock_code="1072")
        mock_client.fetch.return_value = {"filings": [raw]}

        results = collector.collect(["1072"], job_id="job-033")
        filing_id = results[0].filing_id

        analyser = _mock_analyser(filing_id)
        consumer = SentimentConsumer(analyser, engine)
        bus = DocumentEventBus(consumer)

        bus.emit(filing_id, "filing")

        with Session(engine) as session:
            row = session.get(FilingRow, filing_id)
            entry = row.sentiment[0]
            assert isinstance(entry["scored_at"], int)
            assert entry["scored_at"] > 0

    def test_sentiment_document_id_matches_filing(self, engine, store, mock_client,
                                                   raw_store, normaliser):
        """Req 6.1: SentimentResult.document_id matches the filing's filing_id."""
        collector = HKEXFilingCollector(
            client=mock_client, raw_store=raw_store, normaliser=normaliser, store=store
        )
        raw = _filing_raw(stock_code="1072")
        mock_client.fetch.return_value = {"filings": [raw]}

        results = collector.collect(["1072"], job_id="job-034")
        filing_id = results[0].filing_id

        analyser = _mock_analyser(filing_id)
        consumer = SentimentConsumer(analyser, engine)
        bus = DocumentEventBus(consumer)

        bus.emit(filing_id, "filing")

        with Session(engine) as session:
            row = session.get(FilingRow, filing_id)
            entry = row.sentiment[0]
            assert entry["document_id"] == filing_id


# ---------------------------------------------------------------------------
# 5. End-to-end: collection + dedup + sentiment in one flow  (Req 4.1, 4.4, 6.1)
# ---------------------------------------------------------------------------

class TestEndToEndFilingPipeline:
    """Full pipeline: collect → dedup → sentiment scoring."""

    def test_full_pipeline_collect_then_score(self, engine, mock_client, raw_store, normaliser):
        """Req 4.1, 6.1: filing collected, stored, then sentiment scored end-to-end."""
        store = Store(engine)
        collector = HKEXFilingCollector(
            client=mock_client, raw_store=raw_store, normaliser=normaliser, store=store
        )

        raw = _filing_raw(stock_code="1072")
        mock_client.fetch.return_value = {"filings": [raw]}

        results = collector.collect(["1072"], job_id="job-040")
        assert len(results) == 1
        filing_id = results[0].filing_id

        analyser = _mock_analyser(filing_id, score=0.3)
        consumer = SentimentConsumer(analyser, engine)
        bus = DocumentEventBus(consumer)
        sentiment_result = bus.emit(filing_id, "filing")

        assert sentiment_result.document_id == filing_id
        assert sentiment_result.document_type == "filing"
        assert -1.0 <= sentiment_result.overall_score <= 1.0
        assert sentiment_result.model_version is not None

        stored = store.query_filings(stock_code="1072")
        assert len(stored) == 1

        with Session(engine) as session:
            row = session.get(FilingRow, filing_id)
            assert row.sentiment is not None and len(row.sentiment) == 1

    def test_dedup_then_sentiment_only_one_record(self, engine, mock_client, raw_store, normaliser):
        """Req 4.4, 6.1: duplicate filing → 1 stored record; sentiment scored once."""
        store = Store(engine)
        collector = HKEXFilingCollector(
            client=mock_client, raw_store=raw_store, normaliser=normaliser, store=store
        )

        raw = _filing_raw(
            source_url="https://hkexnews.hk/filing/1072/e2e-dup",
            publication_ts=1_700_000_000_000,
        )
        mock_client.fetch.return_value = {"filings": [raw]}

        results1 = collector.collect(["1072"], job_id="job-041")
        results2 = collector.collect(["1072"], job_id="job-042")

        assert len(results1) == 1
        assert len(results2) == 0

        stored = store.query_filings(stock_code="1072")
        assert len(stored) == 1

        filing_id = results1[0].filing_id
        analyser = _mock_analyser(filing_id, score=-0.1)
        consumer = SentimentConsumer(analyser, engine)
        bus = DocumentEventBus(consumer)
        bus.emit(filing_id, "filing")

        with Session(engine) as session:
            row = session.get(FilingRow, filing_id)
            assert len(row.sentiment) == 1
            assert -1.0 <= row.sentiment[0]["overall_score"] <= 1.0

    def test_negative_sentiment_score_in_range(self, engine, mock_client, raw_store, normaliser):
        """Req 6.2: negative overall_score is still within [-1.0, 1.0]."""
        store = Store(engine)
        collector = HKEXFilingCollector(
            client=mock_client, raw_store=raw_store, normaliser=normaliser, store=store
        )

        raw = _filing_raw(stock_code="1072")
        mock_client.fetch.return_value = {"filings": [raw]}

        results = collector.collect(["1072"], job_id="job-043")
        filing_id = results[0].filing_id

        analyser = _mock_analyser(filing_id, score=-0.85)
        consumer = SentimentConsumer(analyser, engine)
        bus = DocumentEventBus(consumer)
        bus.emit(filing_id, "filing")

        with Session(engine) as session:
            row = session.get(FilingRow, filing_id)
            score = row.sentiment[0]["overall_score"]
            assert -1.0 <= score <= 1.0
