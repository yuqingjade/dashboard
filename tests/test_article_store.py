"""Tests for ArticleStore — deduplication and storage behaviour.

Validates: Requirements 1.2, 1.3, 1.6
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timedelta, timezone

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from src.models.article_store import ArticleStore
from src.models.models import Article


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

TICKERS = ["1072.HK", "601012.SH"]
SOURCES = ["Reuters", "Bloomberg", "Caixin", "财联社"]


def make_article(
    ticker: str,
    url: str,
    published_at: datetime,
    headline: str = "Test headline",
    source: str = "Reuters",
    body_snippet: str = "",
) -> Article:
    article_id = hashlib.sha256(f"{ticker}{url}".encode()).hexdigest()
    return Article(
        id=article_id,
        ticker=ticker,
        source=source,
        headline=headline,
        body_snippet=body_snippet,
        published_at=published_at,
        url=url,
    )


def fresh_store() -> ArticleStore:
    return ArticleStore(db_path=":memory:")


# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------


def test_upsert_returns_inserted_count():
    store = fresh_store()
    t = datetime(2024, 1, 1, tzinfo=timezone.utc)
    articles = [
        make_article("1072.HK", "https://example.com/1", t),
        make_article("1072.HK", "https://example.com/2", t),
    ]
    assert store.upsert(articles) == 2


def test_upsert_deduplicates_same_id():
    store = fresh_store()
    t = datetime(2024, 1, 1, tzinfo=timezone.utc)
    article = make_article("1072.HK", "https://example.com/1", t)
    store.upsert([article])
    count = store.upsert([article])
    assert count == 0  # already exists, not inserted again


def test_upsert_retains_earliest_published_at():
    """When two articles share the same id, the earliest published_at is kept."""
    store = fresh_store()
    url = "https://example.com/dup"
    ticker = "1072.HK"
    early = datetime(2024, 1, 1, 8, 0, tzinfo=timezone.utc)
    late = datetime(2024, 1, 1, 12, 0, tzinfo=timezone.utc)

    late_article = make_article(ticker, url, late, headline="Late version")
    early_article = make_article(ticker, url, early, headline="Early version")

    store.upsert([late_article])
    store.upsert([early_article])  # should update to earlier timestamp

    results = store.query(ticker, since=datetime(2024, 1, 1, tzinfo=timezone.utc))
    assert len(results) == 1
    assert results[0].published_at.replace(tzinfo=timezone.utc) == early


def test_upsert_does_not_overwrite_with_later_record():
    """Inserting a later duplicate should NOT replace the stored earlier record."""
    store = fresh_store()
    url = "https://example.com/dup2"
    ticker = "601012.SH"
    early = datetime(2024, 3, 1, tzinfo=timezone.utc)
    late = datetime(2024, 3, 2, tzinfo=timezone.utc)

    store.upsert([make_article(ticker, url, early)])
    store.upsert([make_article(ticker, url, late)])

    results = store.query(ticker, since=datetime(2024, 1, 1, tzinfo=timezone.utc))
    assert len(results) == 1
    assert results[0].published_at.replace(tzinfo=timezone.utc) == early


def test_query_filters_by_ticker_and_since():
    store = fresh_store()
    t1 = datetime(2024, 1, 10, tzinfo=timezone.utc)
    t2 = datetime(2024, 2, 10, tzinfo=timezone.utc)
    store.upsert([
        make_article("1072.HK", "https://a.com/1", t1),
        make_article("1072.HK", "https://a.com/2", t2),
        make_article("601012.SH", "https://b.com/1", t1),
    ])
    results = store.query("1072.HK", since=datetime(2024, 2, 1, tzinfo=timezone.utc))
    assert len(results) == 1
    assert results[0].url == "https://a.com/2"


def test_purge_old_removes_stale_articles():
    store = fresh_store()
    old = datetime(2020, 1, 1, tzinfo=timezone.utc)
    recent = datetime.now(timezone.utc) - timedelta(days=10)
    store.upsert([
        make_article("1072.HK", "https://old.com/1", old),
        make_article("1072.HK", "https://new.com/1", recent),
    ])
    deleted = store.purge_old(retention_days=180)
    assert deleted == 1
    remaining = store.query("1072.HK", since=datetime(2000, 1, 1, tzinfo=timezone.utc))
    assert len(remaining) == 1
    assert "new.com" in remaining[0].url


# ---------------------------------------------------------------------------
# Property-based test — Property 1: Deduplication preserves earliest record
# Validates: Requirements 1.3
# ---------------------------------------------------------------------------

_base_time = datetime(2024, 1, 1, tzinfo=timezone.utc)


@st.composite
def article_groups_with_duplicates(draw):
    """Generate a list of Article objects that may contain duplicate ids.

    Returns a tuple of (articles_to_insert, expected_earliest_per_id).
    """
    num_urls = draw(st.integers(min_value=1, max_value=10))
    urls = [f"https://example.com/article/{i}" for i in range(num_urls)]
    ticker = draw(st.sampled_from(TICKERS))

    articles = []
    expected: dict[str, datetime] = {}

    for url in urls:
        article_id = hashlib.sha256(f"{ticker}{url}".encode()).hexdigest()
        # Generate 1–4 versions of the same article with different timestamps
        num_versions = draw(st.integers(min_value=1, max_value=4))
        offsets = draw(
            st.lists(
                st.integers(min_value=0, max_value=10_000),
                min_size=num_versions,
                max_size=num_versions,
            )
        )
        earliest_offset = min(offsets)
        expected[article_id] = _base_time + timedelta(minutes=earliest_offset)

        for offset in offsets:
            published_at = _base_time + timedelta(minutes=offset)
            articles.append(
                Article(
                    id=article_id,
                    ticker=ticker,
                    source="Reuters",
                    headline=f"Headline for {url} at offset {offset}",
                    body_snippet="",
                    published_at=published_at,
                    url=url,
                )
            )

    return articles, expected, ticker


@given(data=article_groups_with_duplicates())
@settings(max_examples=100)
def test_property1_deduplication_preserves_earliest_record(data):
    """**Property 1: Deduplication preserves earliest record**

    For any collection of articles where two or more share the same id,
    after upsert into ArticleStore exactly one record per id SHALL remain,
    and it SHALL be the one with the earliest published_at timestamp.

    **Validates: Requirements 1.3**
    """
    articles, expected_earliest, ticker = data
    store = fresh_store()

    # Insert all articles (including duplicates)
    store.upsert(articles)

    # Retrieve all stored articles for this ticker
    all_stored = store.query(ticker, since=datetime(2000, 1, 1, tzinfo=timezone.utc))

    stored_by_id: dict[str, Article] = {a.id: a for a in all_stored}

    # One record per unique id
    assert len(stored_by_id) == len(expected_earliest), (
        f"Expected {len(expected_earliest)} unique records, got {len(stored_by_id)}"
    )

    # Each stored record has the earliest published_at for its id
    for article_id, expected_dt in expected_earliest.items():
        assert article_id in stored_by_id, f"Article {article_id} missing from store"
        stored_dt = stored_by_id[article_id].published_at
        if stored_dt.tzinfo is None:
            stored_dt = stored_dt.replace(tzinfo=timezone.utc)
        assert stored_dt == expected_dt, (
            f"For id {article_id}: expected earliest {expected_dt}, got {stored_dt}"
        )
