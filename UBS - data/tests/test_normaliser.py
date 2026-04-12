"""Unit tests for Normaliser.normalise_ohlcv()."""

import pytest
from normaliser.normaliser import Normaliser

VALID_RAW = {
    "ticker": "0700.HK",
    "timestamp": 1700000000000,
    "open": "100.0",
    "high": "105.0",
    "low": "99.0",
    "close": "103.0",
    "volume": 50000,
    "bar_type": "1d",
}


def test_normalise_ohlcv_valid_record():
    n = Normaliser()
    record = n.normalise_ohlcv(VALID_RAW, exchange="HKEX")
    assert record is not None
    assert record.ticker == "0700.HK"
    assert record.timestamp == 1700000000000
    assert record.bar_type == "1d"


def test_normalise_ohlcv_missing_field_returns_none():
    n = Normaliser()
    raw = {**VALID_RAW}
    del raw["close"]
    assert n.normalise_ohlcv(raw, exchange="HKEX") is None


def test_normalise_ohlcv_invalid_exchange_returns_none():
    n = Normaliser()
    assert n.normalise_ohlcv(VALID_RAW, exchange="NYSE") is None


def test_normalise_ohlcv_invalid_bar_type_returns_none():
    n = Normaliser()
    raw = {**VALID_RAW, "bar_type": "5m"}
    assert n.normalise_ohlcv(raw, exchange="SSE") is None


def test_normalise_ohlcv_attaches_exchange():
    n = Normaliser()
    record = n.normalise_ohlcv(VALID_RAW, exchange="SSE", source_job="job-42")
    assert record is not None
    assert record.exchange == "SSE"
    assert record.source_job == "job-42"


# --- FilingRecord tests ---

VALID_FILING = {
    "filing_id": "f-001",
    "source_url": "https://example.com/filing",
    "publication_ts": 1700000000000,
    "stock_code": "0700.HK",
    "filing_type": "annual_report",
    "title": "Annual Report 2023",
    "full_text": "Full text here.",
}


def test_normalise_filing_valid():
    n = Normaliser()
    record = n.normalise_filing(VALID_FILING)
    assert record is not None
    assert record.filing_id == "f-001"
    assert record.stock_code == "0700.HK"
    assert record.raw_payload_ref is None


def test_normalise_filing_missing_field_returns_none():
    n = Normaliser()
    raw = {**VALID_FILING}
    del raw["title"]
    assert n.normalise_filing(raw) is None


# --- NewsRecord tests ---

VALID_NEWS = {
    "article_id": "a-001",
    "source_name": "Reuters",
    "headline": "Market rallies",
    "publication_ts": 1700000000000,
    "body_text": "Stocks rose sharply today.",
    "ticker_tags": ["0700.HK", "9988.HK"],
}


def test_normalise_news_valid():
    n = Normaliser()
    record = n.normalise_news(VALID_NEWS)
    assert record is not None
    assert record.article_id == "a-001"
    assert record.ticker_tags == ["0700.HK", "9988.HK"]
    assert record.author is None


def test_normalise_news_missing_field_returns_none():
    n = Normaliser()
    raw = {**VALID_NEWS}
    del raw["headline"]
    assert n.normalise_news(raw) is None


def test_normalise_news_attaches_raw_payload_ref():
    n = Normaliser()
    record = n.normalise_news(VALID_NEWS, raw_payload_ref="s3://bucket/key")
    assert record is not None
    assert record.raw_payload_ref == "s3://bucket/key"


# --- compute_sector_index tests ---

def test_compute_sector_index_weighted_average():
    n = Normaliser()
    constituents = [
        {"close": "10.0", "market_cap": "100"},
        {"close": "20.0", "market_cap": "200"},
    ]
    # (10*100 + 20*200) / (100+200) = (1000+4000)/300 = 5000/300 = 16.666...
    from decimal import Decimal
    result = n.compute_sector_index(constituents)
    expected = (Decimal("10.0") * Decimal("100") + Decimal("20.0") * Decimal("200")) / Decimal("300")
    assert result == expected


def test_compute_sector_index_empty_raises():
    n = Normaliser()
    with pytest.raises(ValueError, match="empty"):
        n.compute_sector_index([])


def test_compute_sector_index_zero_mktcap_raises():
    n = Normaliser()
    with pytest.raises(ValueError, match="market_cap"):
        n.compute_sector_index([{"close": "10.0", "market_cap": "0"}])


# Feature: market-data-intelligence, Property 1: Normalisation completeness (OHLCV)
# Validates: Requirements 1.2

from decimal import Decimal
from hypothesis import given, settings, assume
from hypothesis import strategies as st

_EXCHANGES = ["HKEX", "SSE"]
_BAR_TYPES = ["tick", "1m", "1d"]

# Strategy for valid positive decimal strings
positive_decimal = st.decimals(
    min_value="0.0001",
    max_value="999999.9999",
    allow_nan=False,
    allow_infinity=False,
).map(str)

# Strategy for valid ticker strings
ticker_strategy = st.text(
    alphabet=st.characters(whitelist_categories=("Lu", "Nd"), whitelist_characters="."),
    min_size=1,
    max_size=20,
).filter(lambda s: len(s.strip()) > 0)

# Strategy for valid raw OHLCV dicts
valid_ohlcv_strategy = st.fixed_dictionaries({
    "ticker": ticker_strategy,
    "timestamp": st.integers(min_value=1, max_value=9_999_999_999_999),
    "open": positive_decimal,
    "high": positive_decimal,
    "low": positive_decimal,
    "close": positive_decimal,
    "volume": st.integers(min_value=0, max_value=10_000_000_000),
    "bar_type": st.sampled_from(_BAR_TYPES),
})


@given(raw=valid_ohlcv_strategy, exchange=st.sampled_from(_EXCHANGES))
@settings(max_examples=100)
def test_property_normalise_ohlcv_completeness(raw, exchange):
    """Property 1: For any valid raw OHLCV dict, normalise_ohlcv() returns a
    canonical OHLCVRecord with all required fields and correct types."""
    n = Normaliser()
    record = n.normalise_ohlcv(raw, exchange=exchange)

    assert record is not None, f"Expected a record but got None for raw={raw}, exchange={exchange}"

    # All required fields must be present
    assert hasattr(record, "exchange")
    assert hasattr(record, "ticker")
    assert hasattr(record, "timestamp")
    assert hasattr(record, "open")
    assert hasattr(record, "high")
    assert hasattr(record, "low")
    assert hasattr(record, "close")
    assert hasattr(record, "volume")
    assert hasattr(record, "bar_type")

    # Type checks
    assert isinstance(record.exchange, str)
    assert isinstance(record.ticker, str)
    assert isinstance(record.timestamp, int)
    assert isinstance(record.open, Decimal)
    assert isinstance(record.high, Decimal)
    assert isinstance(record.low, Decimal)
    assert isinstance(record.close, Decimal)
    assert isinstance(record.volume, int)
    assert isinstance(record.bar_type, str)

    # Value constraints
    assert record.exchange in ("HKEX", "SSE")
    assert record.bar_type in ("tick", "1m", "1d")
    assert record.exchange == exchange
    assert record.ticker == raw["ticker"]
    assert record.timestamp == int(raw["timestamp"])
    assert record.volume == int(raw["volume"])


_REQUIRED_OHLCV_FIELDS = ("ticker", "timestamp", "open", "high", "low", "close", "volume", "bar_type")


@given(
    raw=valid_ohlcv_strategy,
    exchange=st.sampled_from(_EXCHANGES),
    missing_field=st.sampled_from(_REQUIRED_OHLCV_FIELDS),
)
@settings(max_examples=100)
def test_property_normalise_ohlcv_missing_field_rejected(raw, exchange, missing_field):
    """Negative case: when a required field is missing, normalise_ohlcv() must
    not silently produce an incomplete record — it must return None or raise."""
    raw_incomplete = {k: v for k, v in raw.items() if k != missing_field}
    n = Normaliser()
    try:
        result = n.normalise_ohlcv(raw_incomplete, exchange=exchange)
        assert result is None, (
            f"Expected None for missing field '{missing_field}', got {result}"
        )
    except Exception:
        # Raising an exception is also acceptable
        pass


# ---------------------------------------------------------------------------
# Property 3: Exchange identifier persisted on every OHLCV record
# Feature: market-data-intelligence, Property 3: Exchange identifier persisted on every OHLCV record
# Validates: Requirements 1.5
# ---------------------------------------------------------------------------

from sqlalchemy import create_engine as _create_engine
from sqlalchemy.orm import Session as _Session
from store.database import Base as _Base
from store.db_models import OHLCVRow as _OHLCVRow
from store.store import Store as _Store

_VALID_EXCHANGES = {"HKEX", "SSE"}


@given(raw=valid_ohlcv_strategy, exchange=st.sampled_from(list(_VALID_EXCHANGES)))
@settings(max_examples=100)
def test_property3_exchange_identifier_persisted_on_every_ohlcv_record(raw, exchange):
    """Property 3: Exchange identifier persisted on every OHLCV record.

    For any OHLCV record written to the Store, the exchange field SHALL be
    present and SHALL equal one of the valid exchange identifiers {"HKEX", "SSE"}.

    Feature: market-data-intelligence, Property 3: Exchange identifier persisted on every OHLCV record
    Validates: Requirements 1.5 - THE Store SHALL record the source exchange identifier
    (HKEX or SSE) alongside every OHLCV Data_Point.
    """
    n = Normaliser()
    record = n.normalise_ohlcv(raw, exchange=exchange)

    # The normaliser must produce a valid record for valid inputs
    assert record is not None, (
        f"Expected a record but got None for raw={raw}, exchange={exchange}"
    )

    # The exchange field must be present and be one of the valid identifiers
    assert hasattr(record, "exchange"), "OHLCVRecord must have an 'exchange' field"
    assert record.exchange in _VALID_EXCHANGES, (
        f"exchange field must be one of {_VALID_EXCHANGES!r}, got {record.exchange!r}"
    )
    assert record.exchange == exchange, (
        f"exchange field must equal the source exchange '{exchange}', got {record.exchange!r}"
    )

    # Write to the Store and verify the exchange is persisted correctly
    eng = _create_engine("sqlite:///:memory:")
    _Base.metadata.create_all(eng)
    store = _Store(eng)

    store.write_ohlcv([record])

    with _Session(eng) as session:
        row = (
            session.query(_OHLCVRow)
            .filter_by(exchange=exchange, ticker=record.ticker, ts=record.timestamp, bar_type=record.bar_type)
            .one_or_none()
        )

    assert row is not None, (
        f"Expected a persisted row for exchange={exchange!r}, ticker={record.ticker!r}, "
        f"ts={record.timestamp}, bar_type={record.bar_type!r}"
    )
    assert row.exchange in _VALID_EXCHANGES, (
        f"Persisted exchange must be one of {_VALID_EXCHANGES!r}, got {row.exchange!r}"
    )
    assert row.exchange == exchange, (
        f"Persisted exchange must equal '{exchange}', got {row.exchange!r}"
    )

    eng.dispose()


# ---------------------------------------------------------------------------
# Property 1: Normalisation completeness — filings and news
# Feature: market-data-intelligence, Property 1: Normalisation completeness
# Validates: Requirements 5.2
# ---------------------------------------------------------------------------

import uuid as _uuid

# Strategy for non-empty strings (filing / news text fields)
_nonempty_text = st.text(min_size=1, max_size=200).filter(lambda s: s.strip() != "")

# Strategy for valid filing dicts
_valid_filing_strategy = st.fixed_dictionaries({
    "filing_id": st.uuids().map(str),
    "source_url": st.text(min_size=1, max_size=200).filter(lambda s: s.strip() != ""),
    "publication_ts": st.integers(min_value=1, max_value=9_999_999_999_999),
    "stock_code": _nonempty_text,
    "filing_type": _nonempty_text,
    "title": _nonempty_text,
    "full_text": _nonempty_text,
})

# Strategy for valid news dicts (author is optional — include it sometimes)
_valid_news_strategy = st.fixed_dictionaries(
    {
        "article_id": st.uuids().map(str),
        "source_name": _nonempty_text,
        "headline": _nonempty_text,
        "publication_ts": st.integers(min_value=1, max_value=9_999_999_999_999),
        "body_text": _nonempty_text,
        "ticker_tags": st.lists(
            st.text(min_size=1, max_size=16).filter(lambda s: s.strip() != ""),
            min_size=0,
            max_size=10,
        ),
    },
    optional={
        "author": _nonempty_text,
    },
)

_FILING_REQUIRED_FIELDS = (
    "filing_id",
    "source_url",
    "publication_ts",
    "stock_code",
    "filing_type",
    "title",
    "full_text",
)

_NEWS_REQUIRED_FIELDS = (
    "article_id",
    "source_name",
    "headline",
    "publication_ts",
    "body_text",
    "ticker_tags",
)


@given(raw=_valid_filing_strategy, raw_payload_ref=st.one_of(st.none(), _nonempty_text))
@settings(max_examples=100)
def test_property1_normalise_filing_completeness(raw, raw_payload_ref):
    """Property 1 (filings): For any raw filing dict with required fields,
    normalise_filing() produces a FilingRecord with all required fields present
    and correctly typed.

    # Feature: market-data-intelligence, Property 1: Normalisation completeness
    # Validates: Requirements 5.2
    """
    n = Normaliser()
    record = n.normalise_filing(raw, raw_payload_ref=raw_payload_ref)

    assert record is not None, f"Expected a FilingRecord but got None for raw={raw}"

    # All required fields must be present
    assert isinstance(record.filing_id, str) and record.filing_id != ""
    assert isinstance(record.source_url, str) and record.source_url != ""
    assert isinstance(record.publication_ts, int) and record.publication_ts > 0
    assert isinstance(record.stock_code, str) and record.stock_code != ""
    assert isinstance(record.filing_type, str) and record.filing_type != ""
    assert isinstance(record.title, str) and record.title != ""
    assert isinstance(record.full_text, str) and record.full_text != ""

    # raw_payload_ref is passed through as-is
    assert record.raw_payload_ref == raw_payload_ref

    # Values must match the input
    assert record.filing_id == raw["filing_id"]
    assert record.source_url == raw["source_url"]
    assert record.publication_ts == raw["publication_ts"]
    assert record.stock_code == raw["stock_code"]
    assert record.filing_type == raw["filing_type"]
    assert record.title == raw["title"]
    assert record.full_text == raw["full_text"]


@given(
    raw=_valid_filing_strategy,
    missing_field=st.sampled_from(_FILING_REQUIRED_FIELDS),
)
@settings(max_examples=100)
def test_property1_normalise_filing_missing_field_rejected(raw, missing_field):
    """Property 1 (filings, negative): when a required field is missing,
    normalise_filing() must return None or raise — never produce an incomplete record.

    # Feature: market-data-intelligence, Property 1: Normalisation completeness
    # Validates: Requirements 5.2
    """
    raw_incomplete = {k: v for k, v in raw.items() if k != missing_field}
    n = Normaliser()
    try:
        result = n.normalise_filing(raw_incomplete)
        assert result is None, (
            f"Expected None for missing field '{missing_field}', got {result}"
        )
    except Exception:
        pass  # raising is also acceptable


@given(raw=_valid_news_strategy, raw_payload_ref=st.one_of(st.none(), _nonempty_text))
@settings(max_examples=100)
def test_property1_normalise_news_completeness(raw, raw_payload_ref):
    """Property 1 (news): For any raw news dict with required fields,
    normalise_news() produces a NewsRecord with all required fields present
    and correctly typed — headline, publication_ts, source_name, body_text,
    ticker_tags as list, raw_payload_ref.

    # Feature: market-data-intelligence, Property 1: Normalisation completeness
    # Validates: Requirements 5.2
    """
    n = Normaliser()
    record = n.normalise_news(raw, raw_payload_ref=raw_payload_ref)

    assert record is not None, f"Expected a NewsRecord but got None for raw={raw}"

    # Required fields — types and non-null/non-empty where applicable
    assert isinstance(record.article_id, str) and record.article_id != ""
    assert isinstance(record.source_name, str) and record.source_name != ""
    assert isinstance(record.headline, str) and record.headline != ""
    assert isinstance(record.publication_ts, int) and record.publication_ts > 0
    assert isinstance(record.body_text, str) and record.body_text != ""
    assert isinstance(record.ticker_tags, list)

    # raw_payload_ref is passed through as-is
    assert record.raw_payload_ref == raw_payload_ref

    # author is optional — if present in raw it should be preserved
    if raw.get("author") is not None:
        assert record.author == raw["author"]

    # Values must match the input
    assert record.article_id == raw["article_id"]
    assert record.source_name == raw["source_name"]
    assert record.headline == raw["headline"]
    assert record.publication_ts == raw["publication_ts"]
    assert record.body_text == raw["body_text"]
    assert record.ticker_tags == raw["ticker_tags"]


@given(
    raw=_valid_news_strategy,
    missing_field=st.sampled_from(_NEWS_REQUIRED_FIELDS),
)
@settings(max_examples=100)
def test_property1_normalise_news_missing_field_rejected(raw, missing_field):
    """Property 1 (news, negative): when a required field is missing,
    normalise_news() must return None or raise — never produce an incomplete record.

    # Feature: market-data-intelligence, Property 1: Normalisation completeness
    # Validates: Requirements 5.2
    """
    raw_incomplete = {k: v for k, v in raw.items() if k != missing_field}
    n = Normaliser()
    try:
        result = n.normalise_news(raw_incomplete)
        assert result is None, (
            f"Expected None for missing field '{missing_field}', got {result}"
        )
    except Exception:
        pass  # raising is also acceptable


# ---------------------------------------------------------------------------
# Property 10: Filing record completeness
# Feature: market-data-intelligence, Property 10: Filing record completeness
# Validates: Requirements 4.2, 4.3
# ---------------------------------------------------------------------------
# For any filing retrieved from the HKEX disclosure platform, the stored
# FilingRecord SHALL contain a unique filing_id, source_url, publication_ts,
# stock_code, filing_type, title, and full_text — all fields non-null.

from sqlalchemy import create_engine as _create_engine_p10
from sqlalchemy.orm import Session as _Session_p10
from store.database import Base as _Base_p10
from store.store import Store as _Store_p10

_FILING_COMPLETENESS_FIELDS = (
    "filing_id",
    "source_url",
    "publication_ts",
    "stock_code",
    "filing_type",
    "title",
    "full_text",
)


@given(raw=_valid_filing_strategy, raw_payload_ref=st.one_of(st.none(), _nonempty_text))
@settings(max_examples=100)
def test_property10_filing_record_completeness(raw, raw_payload_ref):
    """Property 10: Filing record completeness.

    For any filing retrieved from the HKEX disclosure platform, the stored
    FilingRecord SHALL contain a unique filing_id, source_url, publication_ts,
    stock_code, filing_type, title, and full_text — all fields non-null.

    # Feature: market-data-intelligence, Property 10: Filing record completeness
    # Validates: Requirements 4.2, 4.3
    """
    n = Normaliser()
    record = n.normalise_filing(raw, raw_payload_ref=raw_payload_ref)

    # Normalisation must succeed for a complete raw dict
    assert record is not None, f"Expected a FilingRecord but got None for raw={raw}"

    # All required fields must be non-null and non-empty
    assert record.filing_id is not None and record.filing_id != "", (
        f"filing_id must be non-null and non-empty, got {record.filing_id!r}"
    )
    assert record.source_url is not None and record.source_url != "", (
        f"source_url must be non-null and non-empty, got {record.source_url!r}"
    )
    assert record.publication_ts is not None and record.publication_ts > 0, (
        f"publication_ts must be non-null and positive, got {record.publication_ts!r}"
    )
    assert record.stock_code is not None and record.stock_code != "", (
        f"stock_code must be non-null and non-empty, got {record.stock_code!r}"
    )
    assert record.filing_type is not None and record.filing_type != "", (
        f"filing_type must be non-null and non-empty, got {record.filing_type!r}"
    )
    assert record.title is not None and record.title != "", (
        f"title must be non-null and non-empty, got {record.title!r}"
    )
    assert record.full_text is not None and record.full_text != "", (
        f"full_text must be non-null and non-empty, got {record.full_text!r}"
    )

    # Persist to the Store and verify all fields survive the round-trip
    eng = _create_engine_p10("sqlite:///:memory:")
    _Base_p10.metadata.create_all(eng)
    store = _Store_p10(eng)

    store.write_filing([record])

    with _Session_p10(eng) as session:
        from store.db_models import FilingRow as _FilingRow
        row = (
            session.query(_FilingRow)
            .filter_by(filing_id=record.filing_id)
            .one_or_none()
        )

    assert row is not None, f"Expected a persisted row for filing_id={record.filing_id!r}"

    # All required fields must be non-null in the persisted row
    assert row.filing_id is not None and row.filing_id != ""
    assert row.source_url is not None and row.source_url != ""
    assert row.publication_ts is not None and row.publication_ts > 0
    assert row.stock_code is not None and row.stock_code != ""
    assert row.filing_type is not None and row.filing_type != ""
    assert row.title is not None and row.title != ""
    assert row.full_text is not None and row.full_text != ""

    eng.dispose()


# ---------------------------------------------------------------------------
# Property 7: Market-cap-weighted sector index correctness
# Feature: market-data-intelligence, Property 7: Market-cap-weighted sector index correctness
# Validates: Requirements 3.2
# ---------------------------------------------------------------------------
# For any set of Sector_Universe constituents with associated closing prices
# and market capitalisations, the computed sector index value SHALL equal the
# market-cap-weighted average: Σ(price_i × mktcap_i) / Σ(mktcap_i).

# Strategy for positive floats suitable for price and market_cap values
_positive_float = st.floats(
    min_value=0.0001,
    max_value=1_000_000.0,
    allow_nan=False,
    allow_infinity=False,
)

# Strategy for a non-empty list of (price, market_cap) tuples
_constituents_strategy = st.lists(
    st.tuples(_positive_float, _positive_float),
    min_size=1,
    max_size=50,
)


@given(pairs=_constituents_strategy)
@settings(max_examples=100)
def test_property7_market_cap_weighted_sector_index_correctness(pairs):
    """Property 7: Market-cap-weighted sector index correctness.

    For any set of Sector_Universe constituents with associated closing prices
    and market capitalisations, the computed sector index value SHALL equal the
    market-cap-weighted average: Σ(price_i × mktcap_i) / Σ(mktcap_i).

    # Feature: market-data-intelligence, Property 7: Market-cap-weighted sector index correctness
    # Validates: Requirements 3.2
    """
    n = Normaliser()

    constituents = [{"close": str(price), "market_cap": str(mktcap)} for price, mktcap in pairs]

    result = n.compute_sector_index(constituents)

    # Compute expected value using Decimal arithmetic to match implementation precision
    weighted_sum = Decimal(0)
    total_mktcap = Decimal(0)
    for price, mktcap in pairs:
        d_price = Decimal(str(price))
        d_mktcap = Decimal(str(mktcap))
        weighted_sum += d_price * d_mktcap
        total_mktcap += d_mktcap

    expected = weighted_sum / total_mktcap

    assert result == expected, (
        f"Expected market-cap-weighted average {expected}, got {result} "
        f"for constituents {pairs}"
    )


@given(price=_positive_float, mktcap=_positive_float)
@settings(max_examples=100)
def test_property7_single_constituent_returns_its_price(price, mktcap):
    """Property 7 (single constituent): with one constituent the index equals its closing price.

    Σ(price_i × mktcap_i) / Σ(mktcap_i) = price × mktcap / mktcap = price.

    # Feature: market-data-intelligence, Property 7: Market-cap-weighted sector index correctness
    # Validates: Requirements 3.2
    """
    n = Normaliser()
    constituents = [{"close": str(price), "market_cap": str(mktcap)}]
    result = n.compute_sector_index(constituents)
    # Use float comparison to handle minor Decimal precision differences from
    # float → str → Decimal conversion (price × mktcap / mktcap ≈ price).
    assert float(result) == pytest.approx(price, rel=1e-9), (
        f"Single-constituent index should equal the constituent's price {price}, got {result}"
    )


@given(
    prices=st.lists(_positive_float, min_size=2, max_size=50),
    common_mktcap=_positive_float,
)
@settings(max_examples=100)
def test_property7_equal_market_caps_degenerate_to_simple_average(prices, common_mktcap):
    """Property 7 (equal market caps): when all market caps are equal the
    market-cap-weighted average degenerates to the simple arithmetic mean.

    # Feature: market-data-intelligence, Property 7: Market-cap-weighted sector index correctness
    # Validates: Requirements 3.2
    """
    n = Normaliser()
    constituents = [{"close": str(p), "market_cap": str(common_mktcap)} for p in prices]
    result = n.compute_sector_index(constituents)

    simple_avg = sum(Decimal(str(p)) for p in prices) / Decimal(len(prices))
    # Use approximate comparison to handle minor Decimal precision differences
    # from float → str → Decimal conversion across multiple additions.
    assert float(result) == pytest.approx(float(simple_avg), rel=1e-9), (
        f"Equal-mktcap index should equal simple average {simple_avg}, got {result}"
    )


def test_property7_empty_constituents_raises():
    """Property 7 (edge case): empty constituent list must raise ValueError.

    # Feature: market-data-intelligence, Property 7: Market-cap-weighted sector index correctness
    # Validates: Requirements 3.2
    """
    n = Normaliser()
    with pytest.raises(ValueError):
        n.compute_sector_index([])
