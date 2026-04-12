"""Unit tests for Store.write_ohlcv()."""

from decimal import Decimal
import datetime
import json
import uuid

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from models import OHLCVRecord, FilingRecord, NewsRecord
from store.database import Base
from store.db_models import OHLCVRow, UniverseMembershipRow, FilingRow, NewsArticleRow
from store.store import Store


@pytest.fixture()
def engine():
    eng = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(eng)
    yield eng
    eng.dispose()


def _record(**kwargs) -> OHLCVRecord:
    defaults = dict(
        exchange="XNAS",
        ticker="AAPL",
        timestamp=1_700_000_000_000,
        open=Decimal("150.00"),
        high=Decimal("155.00"),
        low=Decimal("149.00"),
        close=Decimal("153.00"),
        volume=1_000_000,
        bar_type="1d",
    )
    defaults.update(kwargs)
    return OHLCVRecord(**defaults)


def test_write_returns_inserted_count(engine):
    store = Store(engine)
    records = [_record(timestamp=i) for i in range(3)]
    assert store.write_ohlcv(records) == 3


def test_write_empty_list(engine):
    store = Store(engine)
    assert store.write_ohlcv([]) == 0


def test_upsert_skips_duplicates(engine):
    store = Store(engine)
    record = _record()
    assert store.write_ohlcv([record]) == 1
    # Same record again — should be skipped
    assert store.write_ohlcv([record]) == 0


def test_upsert_partial_duplicates(engine):
    store = Store(engine)
    r1 = _record(timestamp=1)
    r2 = _record(timestamp=2)
    store.write_ohlcv([r1, r2])
    # r1 is a dup, r3 is new
    r3 = _record(timestamp=3)
    inserted = store.write_ohlcv([r1, r3])
    assert inserted == 1


def test_rows_persisted_correctly(engine):
    store = Store(engine)
    record = _record()
    store.write_ohlcv([record])
    with Session(engine) as session:
        row = session.scalar(select(OHLCVRow))
    assert row is not None
    assert row.exchange == "XNAS"
    assert row.ticker == "AAPL"
    assert row.ts == 1_700_000_000_000
    assert row.bar_type == "1d"
    assert row.close == Decimal("153.00")


# ---------------------------------------------------------------------------
# query_ohlcv tests
# ---------------------------------------------------------------------------

def test_query_ohlcv_returns_records_within_range(engine):
    store = Store(engine)
    records = [_record(timestamp=t) for t in [100, 200, 300]]
    store.write_ohlcv(records)

    result = store.query_ohlcv("AAPL", "XNAS", from_ts=100, to_ts=200)
    assert [r.timestamp for r in result] == [100, 200]


def test_query_ohlcv_excludes_records_outside_range(engine):
    store = Store(engine)
    records = [_record(timestamp=t) for t in [50, 150, 250]]
    store.write_ohlcv(records)

    result = store.query_ohlcv("AAPL", "XNAS", from_ts=100, to_ts=200)
    assert len(result) == 1
    assert result[0].timestamp == 150


def test_query_ohlcv_filters_by_bar_type(engine):
    store = Store(engine)
    store.write_ohlcv([
        _record(timestamp=100, bar_type="1d"),
        _record(timestamp=200, bar_type="1m"),
    ])

    result = store.query_ohlcv("AAPL", "XNAS", from_ts=0, to_ts=300, bar_type="1d")
    assert len(result) == 1
    assert result[0].bar_type == "1d"


# ---------------------------------------------------------------------------
# query_universe tests
# ---------------------------------------------------------------------------

def _add_membership(engine, universe_id, ticker, effective_from, effective_to=None):
    with Session(engine) as session:
        session.add(UniverseMembershipRow(
            universe_id=universe_id,
            ticker=ticker,
            effective_from=effective_from,
            effective_to=effective_to,
        ))
        session.commit()


def test_query_universe_returns_records_for_active_members(engine):
    store = Store(engine)

    # Two tickers active during the query window
    _add_membership(engine, "SP500", "AAPL", datetime.date(2024, 1, 1))
    _add_membership(engine, "SP500", "MSFT", datetime.date(2024, 1, 1))

    # ts values in milliseconds for 2024-06-01
    ts = 1_717_200_000_000

    store.write_ohlcv([
        _record(ticker="AAPL", timestamp=ts),
        _record(ticker="MSFT", timestamp=ts),
    ])

    result = store.query_universe("SP500", from_ts=ts, to_ts=ts)
    tickers = {r.ticker for r in result}
    assert tickers == {"AAPL", "MSFT"}


def test_query_universe_excludes_inactive_members(engine):
    store = Store(engine)

    # AAPL left the universe before the query window
    _add_membership(
        engine, "SP500", "AAPL",
        effective_from=datetime.date(2020, 1, 1),
        effective_to=datetime.date(2023, 12, 31),
    )
    # MSFT is active
    _add_membership(engine, "SP500", "MSFT", datetime.date(2024, 1, 1))

    ts = 1_717_200_000_000  # 2024-06-01

    store.write_ohlcv([
        _record(ticker="AAPL", timestamp=ts),
        _record(ticker="MSFT", timestamp=ts),
    ])

    result = store.query_universe("SP500", from_ts=ts, to_ts=ts)
    assert all(r.ticker == "MSFT" for r in result)


# ---------------------------------------------------------------------------
# write_filing tests
# ---------------------------------------------------------------------------

def _filing(**kwargs) -> FilingRecord:
    defaults = dict(
        filing_id=str(uuid.uuid4()),
        source_url="https://example.com/filing/1",
        publication_ts=1_700_000_000_000,
        stock_code="AAPL",
        filing_type="10-K",
        title="Annual Report",
        full_text="Full text of the filing.",
    )
    defaults.update(kwargs)
    return FilingRecord(**defaults)


def test_write_filing_inserts_and_deduplicates(engine):
    store = Store(engine)

    f1 = _filing(filing_id=str(uuid.uuid4()), source_url="https://example.com/f1", publication_ts=1000)
    f2 = _filing(filing_id=str(uuid.uuid4()), source_url="https://example.com/f2", publication_ts=2000)

    # Insert two distinct filings
    assert store.write_filing([f1, f2]) == 2

    # Duplicate of f1 (same source_url + publication_ts, different filing_id) — should be skipped
    f1_dup = _filing(filing_id=str(uuid.uuid4()), source_url=f1.source_url, publication_ts=f1.publication_ts)
    assert store.write_filing([f1_dup]) == 0

    # New filing should still insert
    f3 = _filing(filing_id=str(uuid.uuid4()), source_url="https://example.com/f3", publication_ts=3000)
    assert store.write_filing([f3]) == 1

    with Session(engine) as session:
        count = session.query(FilingRow).count()
    assert count == 3


# ---------------------------------------------------------------------------
# write_news tests
# ---------------------------------------------------------------------------

def _news(**kwargs) -> NewsRecord:
    defaults = dict(
        article_id=str(uuid.uuid4()),
        source_name="Reuters",
        headline="Market rallies",
        publication_ts=1_700_000_000_000,
        body_text="Stocks rose sharply today.",
        ticker_tags=["AAPL", "MSFT"],
    )
    defaults.update(kwargs)
    return NewsRecord(**defaults)


def test_write_news_inserts_and_deduplicates(engine):
    store = Store(engine)

    n1 = _news(article_id=str(uuid.uuid4()), source_name="Reuters", headline="Headline A", publication_ts=1000)
    n2 = _news(article_id=str(uuid.uuid4()), source_name="Reuters", headline="Headline B", publication_ts=1000)

    # Insert two distinct articles
    assert store.write_news([n1, n2]) == 2

    # Duplicate of n1 (same source_name + headline + publication_ts) — should be skipped
    n1_dup = _news(article_id=str(uuid.uuid4()), source_name=n1.source_name, headline=n1.headline, publication_ts=n1.publication_ts)
    assert store.write_news([n1_dup]) == 0

    # New article should still insert
    n3 = _news(article_id=str(uuid.uuid4()), source_name="Bloomberg", headline="Headline A", publication_ts=1000)
    assert store.write_news([n3]) == 1

    with Session(engine) as session:
        count = session.query(NewsArticleRow).count()
    assert count == 3


# ---------------------------------------------------------------------------
# query_filings tests
# ---------------------------------------------------------------------------

def test_query_filings_by_stock_code(engine):
    store = Store(engine)
    store.write_filing([
        _filing(filing_id=str(uuid.uuid4()), stock_code="AAPL", source_url="u1", publication_ts=1000),
        _filing(filing_id=str(uuid.uuid4()), stock_code="MSFT", source_url="u2", publication_ts=2000),
    ])
    result = store.query_filings(stock_code="AAPL")
    assert len(result) == 1
    assert result[0].stock_code == "AAPL"


def test_query_filings_by_date_range(engine):
    store = Store(engine)
    store.write_filing([
        _filing(filing_id=str(uuid.uuid4()), source_url="u1", publication_ts=100),
        _filing(filing_id=str(uuid.uuid4()), source_url="u2", publication_ts=200),
        _filing(filing_id=str(uuid.uuid4()), source_url="u3", publication_ts=300),
    ])
    result = store.query_filings(from_ts=150, to_ts=250)
    assert len(result) == 1
    assert result[0].publication_ts == 200


def test_query_filings_ordered_by_ts(engine):
    store = Store(engine)
    store.write_filing([
        _filing(filing_id=str(uuid.uuid4()), source_url="u3", publication_ts=300),
        _filing(filing_id=str(uuid.uuid4()), source_url="u1", publication_ts=100),
        _filing(filing_id=str(uuid.uuid4()), source_url="u2", publication_ts=200),
    ])
    result = store.query_filings()
    assert [r.publication_ts for r in result] == [100, 200, 300]


# ---------------------------------------------------------------------------
# query_news tests
# ---------------------------------------------------------------------------

def test_query_news_by_source_name(engine):
    store = Store(engine)
    store.write_news([
        _news(article_id=str(uuid.uuid4()), source_name="Reuters", headline="H1", publication_ts=1000),
        _news(article_id=str(uuid.uuid4()), source_name="Bloomberg", headline="H2", publication_ts=2000),
    ])
    result = store.query_news(source_name="Reuters")
    assert len(result) == 1
    assert result[0].source_name == "Reuters"


def test_query_news_by_ticker_tag(engine):
    store = Store(engine)
    store.write_news([
        _news(article_id=str(uuid.uuid4()), headline="H1", publication_ts=1000, ticker_tags=["AAPL", "GOOG"]),
        _news(article_id=str(uuid.uuid4()), headline="H2", publication_ts=2000, ticker_tags=["MSFT"]),
    ])
    result = store.query_news(ticker_tag="AAPL")
    assert len(result) == 1
    assert "AAPL" in result[0].ticker_tags


def test_query_news_by_date_range(engine):
    store = Store(engine)
    store.write_news([
        _news(article_id=str(uuid.uuid4()), headline="H1", publication_ts=100),
        _news(article_id=str(uuid.uuid4()), headline="H2", publication_ts=200),
        _news(article_id=str(uuid.uuid4()), headline="H3", publication_ts=300),
    ])
    result = store.query_news(from_ts=150, to_ts=250)
    assert len(result) == 1
    assert result[0].publication_ts == 200


# ---------------------------------------------------------------------------
# export_csv / export_json tests
# ---------------------------------------------------------------------------

def test_export_csv_contains_header_and_rows():
    records = [_record(timestamp=1000), _record(timestamp=2000)]
    data = Store.export_csv(records)
    text = data.decode()
    lines = [l for l in text.splitlines() if l]
    assert lines[0].startswith("exchange,ticker")
    assert len(lines) == 3  # header + 2 rows


def test_export_json_is_valid_array():
    records = [_record(timestamp=1000), _record(timestamp=2000)]
    data = Store.export_json(records)
    parsed = json.loads(data)
    assert isinstance(parsed, list)
    assert len(parsed) == 2
    assert parsed[0]["ticker"] == "AAPL"


def test_export_empty_list_csv():
    data = Store.export_csv([])
    assert isinstance(data, bytes)
    # Should not raise; content is minimal (empty row or just newline)


def test_export_empty_list_json():
    data = Store.export_json([])
    parsed = json.loads(data)
    assert parsed == []


# ---------------------------------------------------------------------------
# Property 5: OHLCV deduplication
# Feature: market-data-intelligence, Property 5: OHLCV deduplication
# Validates: Requirements 2.4
# ---------------------------------------------------------------------------

from hypothesis import given, settings, HealthCheck
from hypothesis import strategies as st
from sqlalchemy import create_engine as _create_engine

# Strategies for generating valid OHLCV field values
_exchanges = st.sampled_from(["HKEX", "SSE"])
_tickers = st.sampled_from(["1072.HK", "601012.SH", "0700.HK", "BABA.HK"])
_bar_types = st.sampled_from(["tick", "1m", "1d"])
_timestamps = st.integers(min_value=1_000_000_000_000, max_value=2_000_000_000_000)
_prices = st.decimals(min_value="0.01", max_value="9999.99", places=2, allow_nan=False, allow_infinity=False)
_volumes = st.integers(min_value=1, max_value=10_000_000)


def _make_ohlcv_record(exchange, ticker, timestamp, bar_type, open_, high, low, close, volume):
    return OHLCVRecord(
        exchange=exchange,
        ticker=ticker,
        timestamp=timestamp,
        open=open_,
        high=high,
        low=low,
        close=close,
        volume=volume,
        bar_type=bar_type,
    )


@st.composite
def ohlcv_batch_with_duplicates(draw):
    """Generate a batch of OHLCVRecords that contains at least one duplicate key."""
    # Draw a pool of unique keys
    num_unique = draw(st.integers(min_value=1, max_value=10))
    keys = []
    seen = set()
    for _ in range(num_unique):
        for _attempt in range(50):
            exchange = draw(_exchanges)
            ticker = draw(_tickers)
            timestamp = draw(_timestamps)
            bar_type = draw(_bar_types)
            key = (exchange, ticker, timestamp, bar_type)
            if key not in seen:
                seen.add(key)
                keys.append(key)
                break

    # Build records: each unique key appears at least once, some appear multiple times
    records = []
    for key in keys:
        exchange, ticker, timestamp, bar_type = key
        # Always add the canonical record
        open_ = draw(_prices)
        high = draw(_prices)
        low = draw(_prices)
        close = draw(_prices)
        volume = draw(_volumes)
        records.append(_make_ohlcv_record(exchange, ticker, timestamp, bar_type, open_, high, low, close, volume))

        # Optionally add a duplicate with different price values (same key)
        if draw(st.booleans()):
            dup_open = draw(_prices)
            dup_high = draw(_prices)
            dup_low = draw(_prices)
            dup_close = draw(_prices)
            dup_volume = draw(_volumes)
            records.append(_make_ohlcv_record(exchange, ticker, timestamp, bar_type, dup_open, dup_high, dup_low, dup_close, dup_volume))

    return records, list(seen)


@given(batch_and_keys=ohlcv_batch_with_duplicates())
@settings(max_examples=100)
def test_property5_ohlcv_deduplication(batch_and_keys):
    """Property 5: OHLCV deduplication.

    For any batch of OHLCV records that contains duplicates sharing the same
    (exchange, ticker, timestamp, bar_type) key, after the Store processes the
    batch the Store SHALL contain exactly one record per unique key — no duplicates.

    Feature: market-data-intelligence, Property 5: OHLCV deduplication
    Validates: Requirements 2.4
    """
    records, unique_keys = batch_and_keys

    # Use a fresh in-memory SQLite DB for each test run
    eng = _create_engine("sqlite:///:memory:")
    Base.metadata.create_all(eng)
    store = Store(eng)

    # Write the batch (which may contain duplicates)
    store.write_ohlcv(records)

    # For each unique key, verify exactly one row exists in the store
    with Session(eng) as session:
        for (exchange, ticker, timestamp, bar_type) in unique_keys:
            count = (
                session.query(OHLCVRow)
                .filter_by(exchange=exchange, ticker=ticker, ts=timestamp, bar_type=bar_type)
                .count()
            )
            assert count == 1, (
                f"Expected exactly 1 row for key ({exchange}, {ticker}, {timestamp}, {bar_type}), "
                f"but found {count}"
            )

    # Also verify total row count equals number of unique keys
    with Session(eng) as session:
        total = session.query(OHLCVRow).count()
    assert total == len(unique_keys), (
        f"Expected {len(unique_keys)} total rows (one per unique key), but found {total}"
    )

    eng.dispose()

# ---------------------------------------------------------------------------
# Property 20: Millisecond timestamp round-trip
# Feature: market-data-intelligence, Property 20: Millisecond timestamp round-trip
# Validates: Requirements 8.1
# ---------------------------------------------------------------------------

# Strategy: any valid millisecond-precision Unix timestamp (year ~2001 to ~2033)
_ms_timestamps = st.integers(min_value=1_000_000_000_000, max_value=2_000_000_000_000)


@given(timestamp=_ms_timestamps)
@settings(max_examples=100)
def test_property20_millisecond_timestamp_round_trip(timestamp):
    """Property 20: Millisecond timestamp round-trip.

    For any OHLCV record written to the Store with a millisecond-precision
    timestamp, reading that record back SHALL return the identical timestamp
    value with no truncation or rounding.

    Feature: market-data-intelligence, Property 20: Millisecond timestamp round-trip
    Validates: Requirements 8.1 - THE Store SHALL retain all OHLCV Data_Points
    with millisecond timestamp precision.
    """
    eng = _create_engine("sqlite:///:memory:")
    Base.metadata.create_all(eng)
    store = Store(eng)

    record = _record(timestamp=timestamp)
    store.write_ohlcv([record])

    results = store.query_ohlcv(
        ticker=record.ticker,
        exchange=record.exchange,
        from_ts=timestamp,
        to_ts=timestamp,
    )

    assert len(results) == 1, (
        f"Expected exactly 1 record for timestamp {timestamp}, got {len(results)}"
    )
    assert results[0].timestamp == timestamp, (
        f"Timestamp round-trip failed: wrote {timestamp}, read back {results[0].timestamp}"
    )

    eng.dispose()


# ---------------------------------------------------------------------------
# Property 11: Filing deduplication idempotence
# Feature: market-data-intelligence, Property 11: Filing deduplication idempotence
# Validates: Requirements 4.4
# ---------------------------------------------------------------------------

# Strategies for generating valid FilingRecord field values
_stock_codes = st.sampled_from(["1072.HK", "601012.SH", "0700.HK", "0005.HK"])
_filing_types = st.sampled_from(["annual_report", "interim_report", "announcement", "circular"])
_source_urls = st.text(
    alphabet=st.characters(whitelist_categories=("Lu", "Ll", "Nd"), whitelist_characters="-_./"),
    min_size=5,
    max_size=60,
).map(lambda s: f"https://example.com/{s}")
_pub_timestamps = st.integers(min_value=1_000_000_000_000, max_value=2_000_000_000_000)
_text_content = st.text(min_size=1, max_size=200)


@st.composite
def filing_record_strategy(draw):
    """Generate a random FilingRecord with a unique filing_id."""
    return FilingRecord(
        filing_id=str(draw(st.uuids())),
        source_url=draw(_source_urls),
        publication_ts=draw(_pub_timestamps),
        stock_code=draw(_stock_codes),
        filing_type=draw(_filing_types),
        title=draw(_text_content),
        full_text=draw(_text_content),
        raw_payload_ref=None,
    )


@given(filing=filing_record_strategy())
@settings(max_examples=100)
def test_property11_filing_deduplication_idempotence(filing):
    """Property 11: Filing deduplication idempotence.

    For any filing already present in the Store (identified by source_url +
    publication_ts), attempting to ingest it again SHALL leave the Store with
    exactly one copy of that filing and SHALL emit a deduplication log event.

    Feature: market-data-intelligence, Property 11: Filing deduplication idempotence
    Validates: Requirements 4.4
    """
    import logging as _logging

    eng = _create_engine("sqlite:///:memory:")
    Base.metadata.create_all(eng)
    store = Store(eng)

    # First write — must succeed
    first_count = store.write_filing([filing])
    assert first_count == 1, f"Expected 1 insert on first write, got {first_count}"

    # Second write of the same filing (same source_url + publication_ts, possibly new filing_id)
    duplicate = FilingRecord(
        filing_id=str(uuid.uuid4()),  # different id, same dedup key
        source_url=filing.source_url,
        publication_ts=filing.publication_ts,
        stock_code=filing.stock_code,
        filing_type=filing.filing_type,
        title=filing.title,
        full_text=filing.full_text,
        raw_payload_ref=filing.raw_payload_ref,
    )

    # Capture log records via a handler attached directly to the logger
    store_logger = _logging.getLogger("store.store")
    log_records: list[_logging.LogRecord] = []

    class _ListHandler(_logging.Handler):
        def emit(self, record: _logging.LogRecord) -> None:
            log_records.append(record)

    handler = _ListHandler()
    handler.setLevel(_logging.INFO)
    store_logger.addHandler(handler)
    original_level = store_logger.level
    store_logger.setLevel(_logging.INFO)
    try:
        second_count = store.write_filing([duplicate])
    finally:
        store_logger.removeHandler(handler)
        store_logger.setLevel(original_level)

    # No new row should be inserted
    assert second_count == 0, (
        f"Expected 0 inserts on duplicate write, got {second_count}"
    )

    # Exactly one record in the store
    with Session(eng) as session:
        total = (
            session.query(FilingRow)
            .filter_by(source_url=filing.source_url, publication_ts=filing.publication_ts)
            .count()
        )
    assert total == 1, (
        f"Expected exactly 1 filing for dedup key "
        f"(source_url={filing.source_url!r}, publication_ts={filing.publication_ts}), "
        f"found {total}"
    )

    # A deduplication log event must have been emitted
    dedup_logs = [r for r in log_records if r.getMessage() == "dedup: filing skipped"]
    assert len(dedup_logs) >= 1, (
        "Expected at least one 'dedup: filing skipped' log entry when re-ingesting a duplicate filing"
    )

    eng.dispose()


# ---------------------------------------------------------------------------
# Property 22: Export format correctness
# Feature: market-data-intelligence, Property 22: Export format correctness
# Validates: Requirements 8.4
# ---------------------------------------------------------------------------

import csv as _csv
import io as _io


# --- Strategies for generating arbitrary record lists ---

@st.composite
def ohlcv_record_strategy(draw):
    """Generate a random OHLCVRecord."""
    return OHLCVRecord(
        exchange=draw(_exchanges),
        ticker=draw(_tickers),
        timestamp=draw(_timestamps),
        open=draw(_prices),
        high=draw(_prices),
        low=draw(_prices),
        close=draw(_prices),
        volume=draw(_volumes),
        bar_type=draw(_bar_types),
        source_job=None,
    )


@st.composite
def news_record_strategy(draw):
    """Generate a random NewsRecord."""
    return NewsRecord(
        article_id=str(draw(st.uuids())),
        source_name=draw(st.sampled_from(["bloomberg", "reuters", "ft"])),
        headline=draw(st.text(min_size=1, max_size=80)),
        publication_ts=draw(_pub_timestamps),
        author=draw(st.one_of(st.none(), st.text(min_size=1, max_size=40))),
        body_text=draw(st.text(min_size=1, max_size=200)),
        ticker_tags=draw(st.lists(st.sampled_from(["1072.HK", "601012.SH"]), min_size=0, max_size=3)),
        raw_payload_ref=None,
    )


# Shared list strategies (0–20 records each)
_ohlcv_list = st.lists(ohlcv_record_strategy(), min_size=0, max_size=20)
_filing_list = st.lists(filing_record_strategy(), min_size=0, max_size=20)
_news_list = st.lists(news_record_strategy(), min_size=0, max_size=20)


@given(records=_ohlcv_list)
@settings(max_examples=100)
def test_property22_export_csv_ohlcv_round_trip(records):
    """Property 22: Export format correctness — OHLCV CSV.

    For any list of OHLCVRecords, exporting as CSV SHALL produce a valid,
    parseable document that contains exactly the same records as the input,
    with no records added or omitted.

    Feature: market-data-intelligence, Property 22: Export format correctness
    Validates: Requirements 8.4
    """
    csv_bytes = Store.export_csv(records)
    assert isinstance(csv_bytes, bytes), "export_csv must return bytes"

    text = csv_bytes.decode("utf-8")
    reader = _csv.DictReader(_io.StringIO(text))
    parsed_rows = list(reader)

    assert len(parsed_rows) == len(records), (
        f"CSV row count mismatch: expected {len(records)}, got {len(parsed_rows)}"
    )

    for i, (record, row) in enumerate(zip(records, parsed_rows)):
        dumped = record.model_dump()
        for field, expected_val in dumped.items():
            assert field in row, f"Field '{field}' missing from CSV row {i}"
            # csv.DictWriter serialises None as '' (empty string); normalise both sides
            csv_expected = "" if expected_val is None else str(expected_val)
            assert row[field] == csv_expected, (
                f"Row {i}, field '{field}': expected {csv_expected!r}, got {row[field]!r}"
            )


@given(records=_filing_list)
@settings(max_examples=100)
def test_property22_export_csv_filing_round_trip(records):
    """Property 22: Export format correctness — FilingRecord CSV.

    Feature: market-data-intelligence, Property 22: Export format correctness
    Validates: Requirements 8.4
    """
    csv_bytes = Store.export_csv(records)
    assert isinstance(csv_bytes, bytes)

    text = csv_bytes.decode("utf-8")
    reader = _csv.DictReader(_io.StringIO(text))
    parsed_rows = list(reader)

    assert len(parsed_rows) == len(records), (
        f"CSV row count mismatch: expected {len(records)}, got {len(parsed_rows)}"
    )

    for i, (record, row) in enumerate(zip(records, parsed_rows)):
        dumped = record.model_dump()
        for field, expected_val in dumped.items():
            assert field in row, f"Field '{field}' missing from CSV row {i}"
            csv_expected = "" if expected_val is None else str(expected_val)
            assert row[field] == csv_expected, (
                f"Row {i}, field '{field}': expected {csv_expected!r}, got {row[field]!r}"
            )


@given(records=_news_list)
@settings(max_examples=100)
def test_property22_export_csv_news_round_trip(records):
    """Property 22: Export format correctness — NewsRecord CSV.

    Feature: market-data-intelligence, Property 22: Export format correctness
    Validates: Requirements 8.4
    """
    csv_bytes = Store.export_csv(records)
    assert isinstance(csv_bytes, bytes)

    text = csv_bytes.decode("utf-8")
    reader = _csv.DictReader(_io.StringIO(text))
    parsed_rows = list(reader)

    assert len(parsed_rows) == len(records), (
        f"CSV row count mismatch: expected {len(records)}, got {len(parsed_rows)}"
    )

    for i, (record, row) in enumerate(zip(records, parsed_rows)):
        dumped = record.model_dump()
        for field, expected_val in dumped.items():
            assert field in row, f"Field '{field}' missing from CSV row {i}"
            csv_expected = "" if expected_val is None else str(expected_val)
            assert row[field] == csv_expected, (
                f"Row {i}, field '{field}': expected {csv_expected!r}, got {row[field]!r}"
            )


@given(records=_ohlcv_list)
@settings(max_examples=100)
def test_property22_export_json_ohlcv_round_trip(records):
    """Property 22: Export format correctness — OHLCV JSON.

    For any list of OHLCVRecords, exporting as JSON SHALL produce a valid,
    parseable document that contains exactly the same records as the input,
    with no records added or omitted.

    Feature: market-data-intelligence, Property 22: Export format correctness
    Validates: Requirements 8.4
    """
    json_bytes = Store.export_json(records)
    assert isinstance(json_bytes, bytes), "export_json must return bytes"

    parsed = json.loads(json_bytes.decode("utf-8"))
    assert isinstance(parsed, list), "JSON export must be a JSON array"
    assert len(parsed) == len(records), (
        f"JSON array length mismatch: expected {len(records)}, got {len(parsed)}"
    )

    for i, (record, obj) in enumerate(zip(records, parsed)):
        dumped = record.model_dump()
        for field, expected_val in dumped.items():
            assert field in obj, f"Field '{field}' missing from JSON object at index {i}"
            # Decimals are serialised as strings by json.dumps(default=str)
            assert str(obj[field]) == str(expected_val), (
                f"JSON index {i}, field '{field}': expected {str(expected_val)!r}, got {str(obj[field])!r}"
            )


@given(records=_filing_list)
@settings(max_examples=100)
def test_property22_export_json_filing_round_trip(records):
    """Property 22: Export format correctness — FilingRecord JSON.

    Feature: market-data-intelligence, Property 22: Export format correctness
    Validates: Requirements 8.4
    """
    json_bytes = Store.export_json(records)
    parsed = json.loads(json_bytes.decode("utf-8"))

    assert isinstance(parsed, list)
    assert len(parsed) == len(records), (
        f"JSON array length mismatch: expected {len(records)}, got {len(parsed)}"
    )

    for i, (record, obj) in enumerate(zip(records, parsed)):
        dumped = record.model_dump()
        for field, expected_val in dumped.items():
            assert field in obj, f"Field '{field}' missing from JSON object at index {i}"
            assert str(obj[field]) == str(expected_val), (
                f"JSON index {i}, field '{field}': expected {str(expected_val)!r}, got {str(obj[field])!r}"
            )


@given(records=_news_list)
@settings(max_examples=100)
def test_property22_export_json_news_round_trip(records):
    """Property 22: Export format correctness — NewsRecord JSON.

    Feature: market-data-intelligence, Property 22: Export format correctness
    Validates: Requirements 8.4
    """
    json_bytes = Store.export_json(records)
    parsed = json.loads(json_bytes.decode("utf-8"))

    assert isinstance(parsed, list)
    assert len(parsed) == len(records), (
        f"JSON array length mismatch: expected {len(records)}, got {len(parsed)}"
    )

    for i, (record, obj) in enumerate(zip(records, parsed)):
        dumped = record.model_dump()
        for field, expected_val in dumped.items():
            assert field in obj, f"Field '{field}' missing from JSON object at index {i}"
            assert str(obj[field]) == str(expected_val), (
                f"JSON index {i}, field '{field}': expected {str(expected_val)!r}, got {str(obj[field])!r}"
            )
