"""Property test for news query filter correctness (Property 13).

# Feature: market-data-intelligence, Property 13: News query filter correctness
# Validates: Requirements 5.5
"""

from __future__ import annotations

import uuid

from hypothesis import given, settings
from hypothesis import strategies as st
from sqlalchemy import create_engine

from models import NewsRecord
from store.database import Base
from store.store import Store

# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------

# Use a small, fixed set of tickers so substring-match collisions are
# predictable and avoidable (e.g. "AAPL" must not be a substring of another
# ticker in the pool).
_TICKERS = ["AAPL", "MSFT", "GOOG", "TSLA", "AMZN"]

# Use a small, fixed set of source names to keep the search space manageable.
_SOURCES = ["bloomberg", "reuters", "ft", "cnbc", "wsj"]

# Timestamp range: 2020-01-01 → 2025-01-01 (Unix ms)
_TS_MIN = 1_577_836_800_000
_TS_MAX = 1_735_689_600_000


@st.composite
def news_record_strategy(draw) -> NewsRecord:
    """Generate a random NewsRecord with a unique article_id."""
    # ticker_tags: 0–3 distinct tickers from the pool
    num_tags = draw(st.integers(min_value=0, max_value=3))
    ticker_tags = draw(
        st.lists(
            st.sampled_from(_TICKERS),
            min_size=num_tags,
            max_size=num_tags,
            unique=True,
        )
    )
    return NewsRecord(
        article_id=str(uuid.uuid4()),
        source_name=draw(st.sampled_from(_SOURCES)),
        headline=draw(st.text(min_size=1, max_size=80)),
        publication_ts=draw(st.integers(min_value=_TS_MIN, max_value=_TS_MAX)),
        author=draw(st.one_of(st.none(), st.text(min_size=1, max_size=40))),
        body_text=draw(st.text(min_size=1, max_size=200)),
        ticker_tags=ticker_tags,
        raw_payload_ref=None,
    )


@st.composite
def news_query_scenario(draw):
    """Generate a batch of NewsRecords plus a random filter combination.

    Returns a dict with:
      records    – list[NewsRecord] to seed the store (deduplicated)
      ticker_tag – optional ticker filter (str | None)
      source_name – optional source filter (str | None)
      from_ts    – optional lower-bound timestamp (int | None)
      to_ts      – optional upper-bound timestamp (int | None)
    """
    # Generate 1–15 news records
    num_records = draw(st.integers(min_value=1, max_value=15))
    raw_records = draw(
        st.lists(news_record_strategy(), min_size=num_records, max_size=num_records)
    )

    # Deduplicate on (source_name, headline, publication_ts) — the store's dedup key
    seen_keys: set[tuple] = set()
    records: list[NewsRecord] = []
    for r in raw_records:
        key = (r.source_name, r.headline, r.publication_ts)
        if key not in seen_keys:
            seen_keys.add(key)
            records.append(r)

    # Draw optional filter values
    ticker_tag = draw(st.one_of(st.none(), st.sampled_from(_TICKERS)))
    source_name = draw(st.one_of(st.none(), st.sampled_from(_SOURCES)))

    # Date range: either None/None or a valid [from_ts, to_ts] window
    use_date_range = draw(st.booleans())
    if use_date_range:
        from_ts = draw(st.integers(min_value=_TS_MIN, max_value=_TS_MAX - 1))
        to_ts = draw(st.integers(min_value=from_ts, max_value=_TS_MAX))
    else:
        from_ts = None
        to_ts = None

    return {
        "records": records,
        "ticker_tag": ticker_tag,
        "source_name": source_name,
        "from_ts": from_ts,
        "to_ts": to_ts,
    }


# ---------------------------------------------------------------------------
# Helper: compute expected result set in Python (ground truth)
# ---------------------------------------------------------------------------

def _matches_filters(
    record: NewsRecord,
    ticker_tag: str | None,
    source_name: str | None,
    from_ts: int | None,
    to_ts: int | None,
) -> bool:
    """Return True iff the record satisfies every specified filter criterion."""
    if ticker_tag is not None and ticker_tag not in record.ticker_tags:
        return False
    if source_name is not None and record.source_name != source_name:
        return False
    if from_ts is not None and record.publication_ts < from_ts:
        return False
    if to_ts is not None and record.publication_ts > to_ts:
        return False
    return True


# ---------------------------------------------------------------------------
# Property 13: News query filter correctness
# ---------------------------------------------------------------------------

@given(scenario=news_query_scenario())
@settings(max_examples=100)
def test_property13_news_query_filter_correctness(scenario):
    """Property 13: News query filter correctness.

    For any news query specifying a ticker_tag, source_name, and/or publication
    date range, all returned NewsRecords SHALL match every specified filter
    criterion, and no qualifying record in the Store SHALL be omitted from the
    result.

    # Feature: market-data-intelligence, Property 13: News query filter correctness
    # Validates: Requirements 5.5
    """
    records: list[NewsRecord] = scenario["records"]
    ticker_tag: str | None = scenario["ticker_tag"]
    source_name: str | None = scenario["source_name"]
    from_ts: int | None = scenario["from_ts"]
    to_ts: int | None = scenario["to_ts"]

    # Fresh in-memory SQLite DB per run
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    store = Store(engine)

    # Seed the store
    store.write_news(records)

    # Compute the expected result set using the Python ground-truth filter
    expected_ids = {
        r.article_id
        for r in records
        if _matches_filters(r, ticker_tag, source_name, from_ts, to_ts)
    }

    # Execute the real Store.query_news() implementation
    result = store.query_news(
        ticker_tag=ticker_tag,
        source_name=source_name,
        from_ts=from_ts,
        to_ts=to_ts,
    )
    result_ids = {r.article_id for r in result}

    # --- Assertion A: no false positives ---
    # Every returned record must satisfy ALL specified filter criteria.
    for r in result:
        assert _matches_filters(r, ticker_tag, source_name, from_ts, to_ts), (
            f"Returned record {r.article_id!r} does not satisfy all filters:\n"
            f"  ticker_tag={ticker_tag!r}, source_name={source_name!r}, "
            f"from_ts={from_ts}, to_ts={to_ts}\n"
            f"  record.ticker_tags={r.ticker_tags!r}, "
            f"record.source_name={r.source_name!r}, "
            f"record.publication_ts={r.publication_ts}"
        )

    # --- Assertion B: no false negatives ---
    # Every record in the store that matches all filters must be returned.
    missing = expected_ids - result_ids
    assert not missing, (
        f"query_news omitted {len(missing)} qualifying record(s): {missing}\n"
        f"  ticker_tag={ticker_tag!r}, source_name={source_name!r}, "
        f"from_ts={from_ts}, to_ts={to_ts}"
    )

    # --- Assertion C: no spurious records ---
    spurious = result_ids - expected_ids
    assert not spurious, (
        f"query_news returned {len(spurious)} unexpected record(s): {spurious}\n"
        f"  ticker_tag={ticker_tag!r}, source_name={source_name!r}, "
        f"from_ts={from_ts}, to_ts={to_ts}"
    )

    engine.dispose()
