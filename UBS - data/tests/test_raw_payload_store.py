"""Unit tests for RawPayloadStore."""

import tempfile
import uuid

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from sqlalchemy import create_engine

from models import FilingRecord, NewsRecord
from store.database import Base
from store.raw_payload_store import RawPayloadStore
from store.store import Store


def test_put_and_get_roundtrip(tmp_path):
    store = RawPayloadStore(base_dir=str(tmp_path))
    payload = '{"price": 123.45}'
    ref = store.put("ohlcv", "rec-001", payload)
    assert store.get(ref) == payload


def test_get_missing_raises_file_not_found(tmp_path):
    store = RawPayloadStore(base_dir=str(tmp_path))
    with pytest.raises(FileNotFoundError):
        store.get(str(tmp_path / "ohlcv" / "nonexistent.json"))


# ---------------------------------------------------------------------------
# Property 21: Raw payload retention
# Feature: market-data-intelligence, Property 21: Raw payload retention
# Validates: Requirements 8.3 - THE Store SHALL retain raw source payloads
# alongside normalised records to allow reprocessing without re-fetching from
# external sources.
# ---------------------------------------------------------------------------

# Strategies for generating valid field values
_stock_codes = st.sampled_from(["1072.HK", "601012.SH", "0700.HK", "0005.HK"])
_filing_types = st.sampled_from(["annual_report", "interim_report", "announcement", "circular"])
_source_names = st.sampled_from(["bloomberg", "reuters", "hkex_news", "sse_news"])
_pub_timestamps = st.integers(min_value=1_000_000_000_000, max_value=2_000_000_000_000)
_text_content = st.text(min_size=1, max_size=200)
_ticker_tags = st.lists(
    st.sampled_from(["1072.HK", "601012.SH", "0700.HK"]),
    min_size=1,
    max_size=3,
    unique=True,
)
_payload_content = st.text(min_size=1, max_size=500)
_categories = st.sampled_from(["ohlcv", "filing", "news"])


@given(payload=_payload_content, category=_categories)
@settings(max_examples=100)
def test_property21_raw_payload_ohlcv_retention(payload, category):
    """Property 21: Raw payload retention (OHLCV path).

    For any raw payload stored via RawPayloadStore (simulating what the
    Collector stores for OHLCV records), the payload SHALL be retrievable
    using the returned raw_payload_ref.

    Feature: market-data-intelligence, Property 21: Raw payload retention
    Validates: Requirements 8.3 - THE Store SHALL retain raw source payloads
    alongside normalised records to allow reprocessing without re-fetching
    from external sources.
    """
    import tempfile

    with tempfile.TemporaryDirectory() as tmp_dir:
        raw_payload_store = RawPayloadStore(base_dir=tmp_dir)
        record_id = str(uuid.uuid4())

        # Store the raw payload (as the Collector would before normalisation)
        ref = raw_payload_store.put(category, record_id, payload)

        # ref must be non-null and non-empty
        assert ref, f"raw_payload_ref must be non-empty, got {ref!r}"

        # The referenced payload must be retrievable and match the original
        retrieved = raw_payload_store.get(ref)
        assert retrieved == payload, (
            f"Raw payload round-trip failed for category={category!r}, "
            f"record_id={record_id!r}: stored {payload!r}, retrieved {retrieved!r}"
        )


@given(
    payload=_payload_content,
    pub_ts=_pub_timestamps,
    stock_code=_stock_codes,
    filing_type=_filing_types,
    title=_text_content,
    full_text=_text_content,
)
@settings(max_examples=100)
def test_property21_raw_payload_filing_retention(
    payload, pub_ts, stock_code, filing_type, title, full_text
):
    """Property 21: Raw payload retention (FilingRecord path).

    For any FilingRecord written to the Store, the raw_payload_ref field
    SHALL be present (non-null, non-empty) and the referenced raw payload
    SHALL be retrievable from the RawPayloadStore.

    Feature: market-data-intelligence, Property 21: Raw payload retention
    Validates: Requirements 8.3 - THE Store SHALL retain raw source payloads
    alongside normalised records to allow reprocessing without re-fetching
    from external sources.
    """
    import tempfile

    with tempfile.TemporaryDirectory() as tmp_dir:
        raw_payload_store = RawPayloadStore(base_dir=tmp_dir)
        record_id = str(uuid.uuid4())

        # Simulate Collector storing the raw payload before normalisation
        ref = raw_payload_store.put("filing", record_id, payload)

        # Build the normalised FilingRecord with the raw_payload_ref attached
        filing = FilingRecord(
            filing_id=record_id,
            source_url=f"https://example.com/filing/{record_id}",
            publication_ts=pub_ts,
            stock_code=stock_code,
            filing_type=filing_type,
            title=title,
            full_text=full_text,
            raw_payload_ref=ref,
        )

        # Write to the Store
        eng = create_engine("sqlite:///:memory:")
        Base.metadata.create_all(eng)
        store = Store(eng)
        store.write_filing([filing])

        # Read back from the Store and verify raw_payload_ref is present
        results = store.query_filings(stock_code=stock_code)
        assert len(results) >= 1
        written = next(r for r in results if r.filing_id == record_id)

        assert written.raw_payload_ref, (
            f"raw_payload_ref must be non-null/non-empty on FilingRecord, got {written.raw_payload_ref!r}"
        )

        # The referenced payload must be retrievable from the RawPayloadStore
        retrieved = raw_payload_store.get(written.raw_payload_ref)
        assert retrieved == payload, (
            f"Raw payload round-trip failed for filing {record_id!r}: "
            f"stored {payload!r}, retrieved {retrieved!r}"
        )

        eng.dispose()


@given(
    payload=_payload_content,
    pub_ts=_pub_timestamps,
    source_name=_source_names,
    headline=_text_content,
    body_text=_text_content,
    ticker_tags=_ticker_tags,
)
@settings(max_examples=100)
def test_property21_raw_payload_news_retention(
    payload, pub_ts, source_name, headline, body_text, ticker_tags
):
    """Property 21: Raw payload retention (NewsRecord path).

    For any NewsRecord written to the Store, the raw_payload_ref field
    SHALL be present (non-null, non-empty) and the referenced raw payload
    SHALL be retrievable from the RawPayloadStore.

    Feature: market-data-intelligence, Property 21: Raw payload retention
    Validates: Requirements 8.3 - THE Store SHALL retain raw source payloads
    alongside normalised records to allow reprocessing without re-fetching
    from external sources.
    """
    import tempfile

    with tempfile.TemporaryDirectory() as tmp_dir:
        raw_payload_store = RawPayloadStore(base_dir=tmp_dir)
        record_id = str(uuid.uuid4())

        # Simulate Collector storing the raw payload before normalisation
        ref = raw_payload_store.put("news", record_id, payload)

        # Build the normalised NewsRecord with the raw_payload_ref attached
        news = NewsRecord(
            article_id=record_id,
            source_name=source_name,
            headline=headline,
            publication_ts=pub_ts,
            body_text=body_text,
            ticker_tags=ticker_tags,
            raw_payload_ref=ref,
        )

        # Write to the Store
        eng = create_engine("sqlite:///:memory:")
        Base.metadata.create_all(eng)
        store = Store(eng)
        store.write_news([news])

        # Read back from the Store and verify raw_payload_ref is present
        results = store.query_news(source_name=source_name)
        assert len(results) >= 1
        written = next(r for r in results if r.article_id == record_id)

        assert written.raw_payload_ref, (
            f"raw_payload_ref must be non-null/non-empty on NewsRecord, got {written.raw_payload_ref!r}"
        )

        # The referenced payload must be retrievable from the RawPayloadStore
        retrieved = raw_payload_store.get(written.raw_payload_ref)
        assert retrieved == payload, (
            f"Raw payload round-trip failed for news article {record_id!r}: "
            f"stored {payload!r}, retrieved {retrieved!r}"
        )

        eng.dispose()
