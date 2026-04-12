"""Integration tests for end-to-end OHLCV collection, normalisation, and storage.

Tests cover:
  - Full pipeline: mocked HKEX/SSE API → Collector → Normaliser → Store
  - Canonical OHLCVRecord schema (all required fields present)
  - Records queryable from Store after pipeline runs
  - Backfill: date-range retrieval from mocked source → Normaliser → Store
  - Deduplication: running the pipeline twice produces only one copy in the Store

Requirements: 1.1, 1.2, 1.4, 2.1, 2.2
"""

from __future__ import annotations

import tempfile
import uuid
from datetime import date
from decimal import Decimal
from unittest.mock import MagicMock

import pytest
from sqlalchemy import create_engine

from collector.backfill_collector import BackfillCollector
from collector.client import CollectorClient
from collector.market_collectors import HKEXMarketCollector, SSEMarketCollector
from models import OHLCVRecord
from normaliser.normaliser import Normaliser
from store.database import Base
from store.raw_payload_store import RawPayloadStore
from store.store import Store


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def engine():
    eng = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(eng)
    return eng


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


def _hkex_raw(ticker: str = "1072.HK", ts: int = 1_700_000_000_000) -> dict:
    return {
        "ticker": ticker,
        "timestamp": ts,
        "open": "10.50",
        "high": "11.20",
        "low": "10.10",
        "close": "10.90",
        "volume": 500_000,
        "bar_type": "1d",
    }


def _sse_raw(ticker: str = "601012.SH", ts: int = 1_700_000_060_000) -> dict:
    return {
        "ticker": ticker,
        "timestamp": ts,
        "open": "25.00",
        "high": "26.50",
        "low": "24.80",
        "close": "26.00",
        "volume": 1_200_000,
        "bar_type": "1d",
    }


# ---------------------------------------------------------------------------
# 1. Full pipeline: Collector → Normaliser → Store (Req 1.1, 1.2)
# ---------------------------------------------------------------------------

class TestFullPipelineHKEX:
    """HKEX real-time collection end-to-end."""

    def test_hkex_pipeline_writes_record_to_store(self, mock_client, raw_store, normaliser, store):
        """Req 1.1, 1.2: fetched OHLCV is normalised and written to the Store."""
        mock_client.fetch.return_value = _hkex_raw()
        collector = HKEXMarketCollector(
            client=mock_client, raw_store=raw_store, normaliser=normaliser
        )
        job_id = str(uuid.uuid4())

        records = collector.collect(["1072.HK"], job_id=job_id)
        written = store.write_ohlcv(records)

        assert written == 1
        stored = store.query_ohlcv(
            ticker="1072.HK", exchange="HKEX", from_ts=0, to_ts=2_000_000_000_000
        )
        assert len(stored) == 1

    def test_hkex_pipeline_canonical_schema(self, mock_client, raw_store, normaliser, store):
        """Req 1.2: stored record has all canonical OHLCVRecord fields with correct types."""
        mock_client.fetch.return_value = _hkex_raw()
        collector = HKEXMarketCollector(
            client=mock_client, raw_store=raw_store, normaliser=normaliser
        )
        records = collector.collect(["1072.HK"], job_id=str(uuid.uuid4()))
        store.write_ohlcv(records)

        stored = store.query_ohlcv(
            ticker="1072.HK", exchange="HKEX", from_ts=0, to_ts=2_000_000_000_000
        )
        rec = stored[0]

        # All required fields present and correctly typed
        assert isinstance(rec, OHLCVRecord)
        assert rec.exchange == "HKEX"
        assert rec.ticker == "1072.HK"
        assert isinstance(rec.timestamp, int)
        assert isinstance(rec.open, Decimal) and rec.open > 0
        assert isinstance(rec.high, Decimal) and rec.high > 0
        assert isinstance(rec.low, Decimal) and rec.low > 0
        assert isinstance(rec.close, Decimal) and rec.close > 0
        assert isinstance(rec.volume, int) and rec.volume >= 0
        assert rec.bar_type in ("tick", "1m", "1d")

    def test_hkex_exchange_identifier_persisted(self, mock_client, raw_store, normaliser, store):
        """Req 1.5 (via 1.2): exchange field is 'HKEX' on every stored record."""
        mock_client.fetch.return_value = _hkex_raw()
        collector = HKEXMarketCollector(
            client=mock_client, raw_store=raw_store, normaliser=normaliser
        )
        records = collector.collect(["1072.HK"], job_id=str(uuid.uuid4()))
        store.write_ohlcv(records)

        stored = store.query_ohlcv(
            ticker="1072.HK", exchange="HKEX", from_ts=0, to_ts=2_000_000_000_000
        )
        assert all(r.exchange == "HKEX" for r in stored)


class TestFullPipelineSSE:
    """SSE real-time collection end-to-end."""

    def test_sse_pipeline_writes_record_to_store(self, mock_client, raw_store, normaliser, store):
        """Req 1.1, 1.2: SSE OHLCV is normalised and written to the Store."""
        mock_client.fetch.return_value = _sse_raw()
        collector = SSEMarketCollector(
            client=mock_client, raw_store=raw_store, normaliser=normaliser
        )
        records = collector.collect(["601012.SH"], job_id=str(uuid.uuid4()))
        written = store.write_ohlcv(records)

        assert written == 1
        stored = store.query_ohlcv(
            ticker="601012.SH", exchange="SSE", from_ts=0, to_ts=2_000_000_000_000
        )
        assert len(stored) == 1

    def test_sse_exchange_identifier_persisted(self, mock_client, raw_store, normaliser, store):
        """Req 1.5 (via 1.2): exchange field is 'SSE' on every stored record."""
        mock_client.fetch.return_value = _sse_raw()
        collector = SSEMarketCollector(
            client=mock_client, raw_store=raw_store, normaliser=normaliser
        )
        records = collector.collect(["601012.SH"], job_id=str(uuid.uuid4()))
        store.write_ohlcv(records)

        stored = store.query_ohlcv(
            ticker="601012.SH", exchange="SSE", from_ts=0, to_ts=2_000_000_000_000
        )
        assert all(r.exchange == "SSE" for r in stored)

    def test_sse_pipeline_canonical_schema(self, mock_client, raw_store, normaliser, store):
        """Req 1.2: SSE stored record has all canonical OHLCVRecord fields."""
        mock_client.fetch.return_value = _sse_raw()
        collector = SSEMarketCollector(
            client=mock_client, raw_store=raw_store, normaliser=normaliser
        )
        records = collector.collect(["601012.SH"], job_id=str(uuid.uuid4()))
        store.write_ohlcv(records)

        stored = store.query_ohlcv(
            ticker="601012.SH", exchange="SSE", from_ts=0, to_ts=2_000_000_000_000
        )
        rec = stored[0]
        assert isinstance(rec, OHLCVRecord)
        assert rec.exchange == "SSE"
        assert rec.ticker == "601012.SH"
        assert isinstance(rec.timestamp, int)
        assert rec.open > 0 and rec.high > 0 and rec.low > 0 and rec.close > 0
        assert rec.volume >= 0
        assert rec.bar_type in ("tick", "1m", "1d")


# ---------------------------------------------------------------------------
# 2. Both target equities collected in one job (Req 1.1, 1.4)
# ---------------------------------------------------------------------------

class TestBothTargetEquities:
    """Both 1072.HK and 601012.SH collected and stored in a single pipeline run."""

    def test_both_equities_written_and_queryable(self, raw_store, normaliser, store):
        """Req 1.1, 1.4: pipeline collects both target equities without gaps."""
        hkex_client = MagicMock(spec=CollectorClient)
        hkex_client.fetch.return_value = _hkex_raw()
        sse_client = MagicMock(spec=CollectorClient)
        sse_client.fetch.return_value = _sse_raw()

        hkex_collector = HKEXMarketCollector(
            client=hkex_client, raw_store=raw_store, normaliser=normaliser
        )
        sse_collector = SSEMarketCollector(
            client=sse_client, raw_store=raw_store, normaliser=normaliser
        )

        job_id = str(uuid.uuid4())
        hkex_records = hkex_collector.collect(["1072.HK"], job_id=job_id)
        sse_records = sse_collector.collect(["601012.SH"], job_id=job_id)

        store.write_ohlcv(hkex_records)
        store.write_ohlcv(sse_records)

        hkex_stored = store.query_ohlcv(
            ticker="1072.HK", exchange="HKEX", from_ts=0, to_ts=2_000_000_000_000
        )
        sse_stored = store.query_ohlcv(
            ticker="601012.SH", exchange="SSE", from_ts=0, to_ts=2_000_000_000_000
        )

        assert len(hkex_stored) == 1
        assert len(sse_stored) == 1
        assert hkex_stored[0].ticker == "1072.HK"
        assert sse_stored[0].ticker == "601012.SH"


# ---------------------------------------------------------------------------
# 3. Deduplication: running the pipeline twice produces only one copy (Req 2.4)
# ---------------------------------------------------------------------------

class TestDeduplication:
    """Running the pipeline twice with identical data produces exactly one record."""

    def test_hkex_dedup_on_double_run(self, mock_client, raw_store, normaliser, store):
        """Req 2.4: identical (exchange, ticker, timestamp, bar_type) written twice → 1 row."""
        mock_client.fetch.return_value = _hkex_raw()
        collector = HKEXMarketCollector(
            client=mock_client, raw_store=raw_store, normaliser=normaliser
        )
        job_id = str(uuid.uuid4())

        # First run
        records = collector.collect(["1072.HK"], job_id=job_id)
        store.write_ohlcv(records)

        # Second run — same raw data, same dedup key
        records2 = collector.collect(["1072.HK"], job_id=job_id)
        store.write_ohlcv(records2)

        stored = store.query_ohlcv(
            ticker="1072.HK", exchange="HKEX", from_ts=0, to_ts=2_000_000_000_000
        )
        assert len(stored) == 1, "Duplicate record was inserted; dedup failed"

    def test_sse_dedup_on_double_run(self, mock_client, raw_store, normaliser, store):
        """Req 2.4: SSE duplicate write produces exactly one stored record."""
        mock_client.fetch.return_value = _sse_raw()
        collector = SSEMarketCollector(
            client=mock_client, raw_store=raw_store, normaliser=normaliser
        )
        job_id = str(uuid.uuid4())

        records = collector.collect(["601012.SH"], job_id=job_id)
        store.write_ohlcv(records)
        records2 = collector.collect(["601012.SH"], job_id=job_id)
        store.write_ohlcv(records2)

        stored = store.query_ohlcv(
            ticker="601012.SH", exchange="SSE", from_ts=0, to_ts=2_000_000_000_000
        )
        assert len(stored) == 1, "Duplicate SSE record was inserted; dedup failed"

    def test_different_timestamps_not_deduped(self, raw_store, normaliser, store):
        """Distinct timestamps produce distinct records (dedup key includes timestamp)."""
        client = MagicMock(spec=CollectorClient)
        collector = HKEXMarketCollector(
            client=client, raw_store=raw_store, normaliser=normaliser
        )
        job_id = str(uuid.uuid4())

        client.fetch.return_value = _hkex_raw(ts=1_700_000_000_000)
        records1 = collector.collect(["1072.HK"], job_id=job_id)
        store.write_ohlcv(records1)

        client.fetch.return_value = _hkex_raw(ts=1_700_000_060_000)
        records2 = collector.collect(["1072.HK"], job_id=job_id)
        store.write_ohlcv(records2)

        stored = store.query_ohlcv(
            ticker="1072.HK", exchange="HKEX", from_ts=0, to_ts=2_000_000_000_000
        )
        assert len(stored) == 2


# ---------------------------------------------------------------------------
# 4. Backfill: date-range retrieval → Normaliser → Store (Req 2.1, 2.2)
# ---------------------------------------------------------------------------

class TestBackfillPipeline:
    """BackfillCollector retrieves a date range from mocked source and stores records."""

    def _make_backfill_collector(self, client, engine, raw_store):
        return BackfillCollector(
            client=client,
            raw_store=raw_store,
            normaliser=Normaliser(),
            store=Store(engine),
            source="HKEX",
            exchange="HKEX",
            base_url="https://api.hkex.example.com",
            engine=engine,
        )

    def test_backfill_daily_records_written_for_date_range(
        self, mock_client, raw_store, engine, store
    ):
        """Req 2.1: backfill retrieves daily OHLCV for each date in the range."""
        # Each day returns a distinct timestamp so all 3 records are unique
        timestamps = [1_700_000_000_000, 1_700_086_400_000, 1_700_172_800_000]
        call_count = [0]

        def side_effect(url, params=None):
            ts = timestamps[call_count[0] % len(timestamps)]
            call_count[0] += 1
            return _hkex_raw(ts=ts)

        mock_client.fetch.side_effect = side_effect
        collector = self._make_backfill_collector(mock_client, engine, raw_store)

        result = collector.run(
            ticker="1072.HK",
            from_date=date(2023, 11, 15),
            to_date=date(2023, 11, 17),
        )

        assert result.records_fetched == 3
        assert result.records_failed == 0

        stored = store.query_ohlcv(
            ticker="1072.HK", exchange="HKEX", from_ts=0, to_ts=2_000_000_000_000
        )
        assert len(stored) == 3

    def test_backfill_intraday_bar_types_stored(self, mock_client, raw_store, engine, store):
        """Req 2.2: backfill can store intraday (1m) bar data."""
        intraday_raw = {**_hkex_raw(), "bar_type": "1m"}
        mock_client.fetch.return_value = intraday_raw
        collector = self._make_backfill_collector(mock_client, engine, raw_store)

        collector.run(
            ticker="1072.HK",
            from_date=date(2023, 11, 15),
            to_date=date(2023, 11, 15),
            bar_type="1m",
        )

        stored = store.query_ohlcv(
            ticker="1072.HK", exchange="HKEX", from_ts=0, to_ts=2_000_000_000_000,
            bar_type="1m",
        )
        assert len(stored) == 1
        assert stored[0].bar_type == "1m"

    def test_backfill_result_contains_job_metadata(self, mock_client, raw_store, engine):
        """Req 2.1: CollectorResult contains job_id, records_fetched, completed_at."""
        mock_client.fetch.return_value = _hkex_raw()
        collector = self._make_backfill_collector(mock_client, engine, raw_store)

        result = collector.run(
            ticker="1072.HK",
            from_date=date(2023, 11, 15),
            to_date=date(2023, 11, 15),
        )

        assert result.job_id is not None
        assert result.records_fetched >= 0
        assert result.completed_at is not None

    def test_backfill_dedup_on_repeated_run(self, mock_client, raw_store, engine, store):
        """Req 2.4: running backfill twice for the same date produces one record."""
        mock_client.fetch.return_value = _hkex_raw()
        collector = self._make_backfill_collector(mock_client, engine, raw_store)

        collector.run(
            ticker="1072.HK",
            from_date=date(2023, 11, 15),
            to_date=date(2023, 11, 15),
        )
        collector.run(
            ticker="1072.HK",
            from_date=date(2023, 11, 15),
            to_date=date(2023, 11, 15),
        )

        stored = store.query_ohlcv(
            ticker="1072.HK", exchange="HKEX", from_ts=0, to_ts=2_000_000_000_000
        )
        assert len(stored) == 1, "Backfill dedup failed: duplicate record found"

    def test_backfill_gap_logged_when_no_data(self, mock_client, raw_store, engine, caplog):
        """Req 2.3: gap is logged when source returns no data for a date."""
        import logging

        mock_client.fetch.return_value = {}
        collector = self._make_backfill_collector(mock_client, engine, raw_store)

        with caplog.at_level(logging.WARNING, logger="collector"):
            result = collector.run(
                ticker="1072.HK",
                from_date=date(2023, 11, 15),
                to_date=date(2023, 11, 15),
            )

        assert result.records_fetched == 0
        assert "GAP" in caplog.text


# ---------------------------------------------------------------------------
# 5. Normaliser rejects invalid raw payloads (Req 1.2)
# ---------------------------------------------------------------------------

class TestNormaliserRejection:
    """Invalid raw payloads are rejected by the Normaliser and not written to the Store."""

    def test_missing_field_not_written(self, mock_client, raw_store, normaliser, store):
        """Req 1.2: record missing a required field is dropped before Store write."""
        bad_raw = _hkex_raw()
        del bad_raw["close"]
        mock_client.fetch.return_value = bad_raw

        collector = HKEXMarketCollector(
            client=mock_client, raw_store=raw_store, normaliser=normaliser
        )
        records = collector.collect(["1072.HK"], job_id=str(uuid.uuid4()))
        store.write_ohlcv(records)

        stored = store.query_ohlcv(
            ticker="1072.HK", exchange="HKEX", from_ts=0, to_ts=2_000_000_000_000
        )
        assert len(stored) == 0

    def test_negative_price_not_written(self, mock_client, raw_store, normaliser, store):
        """Req 1.2: record with non-positive price is rejected by the Normaliser."""
        bad_raw = {**_hkex_raw(), "close": "-1.00"}
        mock_client.fetch.return_value = bad_raw

        collector = HKEXMarketCollector(
            client=mock_client, raw_store=raw_store, normaliser=normaliser
        )
        records = collector.collect(["1072.HK"], job_id=str(uuid.uuid4()))
        store.write_ohlcv(records)

        stored = store.query_ohlcv(
            ticker="1072.HK", exchange="HKEX", from_ts=0, to_ts=2_000_000_000_000
        )
        assert len(stored) == 0


# ---------------------------------------------------------------------------
# 6. Store query returns correct records (Req 1.2, 1.4)
# ---------------------------------------------------------------------------

class TestStoreQuery:
    """Records are queryable from the Store after the pipeline runs."""

    def test_query_by_time_range_returns_only_matching_records(
        self, mock_client, raw_store, normaliser, store
    ):
        """Req 1.4: time-range query returns only records within the specified window."""
        client = MagicMock(spec=CollectorClient)
        collector = HKEXMarketCollector(
            client=client, raw_store=raw_store, normaliser=normaliser
        )
        job_id = str(uuid.uuid4())

        # Write three records at different timestamps
        for ts in [1_000_000_000_000, 1_500_000_000_000, 2_000_000_000_000]:
            client.fetch.return_value = _hkex_raw(ts=ts)
            recs = collector.collect(["1072.HK"], job_id=job_id)
            store.write_ohlcv(recs)

        # Query only the middle window
        result = store.query_ohlcv(
            ticker="1072.HK",
            exchange="HKEX",
            from_ts=1_200_000_000_000,
            to_ts=1_800_000_000_000,
        )
        assert len(result) == 1
        assert result[0].timestamp == 1_500_000_000_000

    def test_query_returns_records_ordered_by_timestamp(
        self, mock_client, raw_store, normaliser, store
    ):
        """Records returned by query_ohlcv are ordered by timestamp ascending."""
        client = MagicMock(spec=CollectorClient)
        collector = HKEXMarketCollector(
            client=client, raw_store=raw_store, normaliser=normaliser
        )
        job_id = str(uuid.uuid4())

        for ts in [1_700_000_120_000, 1_700_000_060_000, 1_700_000_000_000]:
            client.fetch.return_value = _hkex_raw(ts=ts)
            recs = collector.collect(["1072.HK"], job_id=job_id)
            store.write_ohlcv(recs)

        result = store.query_ohlcv(
            ticker="1072.HK", exchange="HKEX", from_ts=0, to_ts=2_000_000_000_000
        )
        timestamps = [r.timestamp for r in result]
        assert timestamps == sorted(timestamps)

    def test_query_by_bar_type_filters_correctly(
        self, raw_store, normaliser, store
    ):
        """query_ohlcv with bar_type filter returns only matching bar types."""
        client = MagicMock(spec=CollectorClient)
        collector = HKEXMarketCollector(
            client=client, raw_store=raw_store, normaliser=normaliser
        )
        job_id = str(uuid.uuid4())

        client.fetch.return_value = {**_hkex_raw(ts=1_700_000_000_000), "bar_type": "1d"}
        store.write_ohlcv(collector.collect(["1072.HK"], job_id=job_id))

        client.fetch.return_value = {**_hkex_raw(ts=1_700_000_060_000), "bar_type": "1m"}
        store.write_ohlcv(collector.collect(["1072.HK"], job_id=job_id))

        daily = store.query_ohlcv(
            ticker="1072.HK", exchange="HKEX", from_ts=0, to_ts=2_000_000_000_000,
            bar_type="1d",
        )
        intraday = store.query_ohlcv(
            ticker="1072.HK", exchange="HKEX", from_ts=0, to_ts=2_000_000_000_000,
            bar_type="1m",
        )

        assert all(r.bar_type == "1d" for r in daily)
        assert all(r.bar_type == "1m" for r in intraday)
        assert len(daily) == 1
        assert len(intraday) == 1
