"""Tests for ClusteringEngine — theme classification and keyword extraction.

Validates: Requirements 2.1, 2.2, 2.3, 2.4
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from src.models.models import Article
from src.nlp.clustering_engine import (
    INSUFFICIENT_DATA,
    THEMES,
    ClusteringEngine,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

TICKERS = ["1072.HK", "601012.SH"]
SOURCES = ["Reuters", "Bloomberg", "Caixin", "财联社"]

_THEME_HEADLINES: dict[str, str] = {
    "Policy": "Government approves new renewable energy subsidy policy",
    "Orders/Backlog": "Company wins major contract order for equipment delivery",
    "Earnings": "Quarterly earnings revenue profit results beat expectations",
    "Macro": "GDP growth inflation interest rate macroeconomic outlook",
    "Competition": "Competitor gains market share pricing rivalry industry",
}


def make_article(
    ticker: str = "1072.HK",
    headline: str = "Test headline about policy regulation",
    body_snippet: str = "",
    theme: str | None = None,
    url: str | None = None,
) -> Article:
    url = url or f"https://example.com/{hashlib.md5(headline.encode()).hexdigest()}"
    article_id = hashlib.sha256(f"{ticker}{url}".encode()).hexdigest()
    return Article(
        id=article_id,
        ticker=ticker,
        source="Reuters",
        headline=headline,
        body_snippet=body_snippet,
        published_at=datetime(2024, 1, 1, tzinfo=timezone.utc),
        url=url,
        theme=theme,
    )


def make_articles_for_theme(
    ticker: str, theme: str, count: int
) -> list[Article]:
    headline = _THEME_HEADLINES.get(theme, f"{theme} related news article")
    return [
        make_article(
            ticker=ticker,
            headline=f"{headline} #{i}",
            body_snippet=f"Details about {theme.lower()} topic number {i}",
            theme=theme,
            url=f"https://example.com/{ticker}/{theme}/{i}",
        )
        for i in range(count)
    ]


# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------


def test_classify_assigns_theme_to_all_articles():
    """Every article must have a non-null theme after classify."""
    engine = ClusteringEngine()
    articles = [
        make_article(headline=headline)
        for headline in _THEME_HEADLINES.values()
    ]
    result = engine.classify(articles)
    for article in result:
        assert article.theme is not None
        assert article.theme in THEMES, f"Unexpected theme: {article.theme!r}"


def test_classify_returns_same_list():
    """classify should return the same list object (mutates in-place)."""
    engine = ClusteringEngine()
    articles = [make_article()]
    returned = engine.classify(articles)
    assert returned is articles


def test_classify_empty_list():
    """classify on empty list returns empty list without error."""
    engine = ClusteringEngine()
    assert engine.classify([]) == []


def test_insufficient_data_guard_below_threshold():
    """extract_keywords returns 'Insufficient Data' when article count < 5."""
    engine = ClusteringEngine()
    # 4 articles — below the threshold of 5
    articles = make_articles_for_theme("1072.HK", "Policy", 4)
    result = engine.extract_keywords(articles)
    assert result["1072.HK"]["Policy"] == INSUFFICIENT_DATA


def test_insufficient_data_guard_at_threshold():
    """extract_keywords returns a keyword list when article count == 5."""
    engine = ClusteringEngine()
    articles = make_articles_for_theme("1072.HK", "Policy", 5)
    result = engine.extract_keywords(articles)
    assert isinstance(result["1072.HK"]["Policy"], list)
    assert len(result["1072.HK"]["Policy"]) > 0


def test_extract_keywords_returns_at_most_10():
    """extract_keywords returns at most 10 keywords per (ticker, theme)."""
    engine = ClusteringEngine()
    articles = make_articles_for_theme("1072.HK", "Earnings", 20)
    result = engine.extract_keywords(articles)
    kws = result["1072.HK"]["Earnings"]
    assert isinstance(kws, list)
    assert len(kws) <= 10


def test_extract_keywords_separates_tickers():
    """Keywords are grouped per ticker independently."""
    engine = ClusteringEngine()
    articles = (
        make_articles_for_theme("1072.HK", "Macro", 6)
        + make_articles_for_theme("601012.SH", "Macro", 3)  # below threshold
    )
    result = engine.extract_keywords(articles)
    assert isinstance(result["1072.HK"]["Macro"], list)
    assert result["601012.SH"]["Macro"] == INSUFFICIENT_DATA


def test_theme_assignment_exhaustive():
    """No article has a null theme after processing."""
    engine = ClusteringEngine()
    articles = [
        make_article(headline=f"Article about topic {i}", url=f"https://x.com/{i}")
        for i in range(20)
    ]
    engine.classify(articles)
    for article in articles:
        assert article.theme is not None
        assert article.theme in THEMES


def test_extract_keywords_skips_unthemed_articles():
    """Articles with theme=None are ignored in extract_keywords."""
    engine = ClusteringEngine()
    articles = make_articles_for_theme("1072.HK", "Policy", 5)
    articles.append(make_article(ticker="1072.HK", theme=None))
    result = engine.extract_keywords(articles)
    # Should still work; the unthemed article is ignored
    assert "Policy" in result["1072.HK"]


# ---------------------------------------------------------------------------
# Property-based tests
# ---------------------------------------------------------------------------

_ALLOWED_THEMES = set(THEMES) | {INSUFFICIENT_DATA}

# Module-level engine so the embedding model is loaded only once across all property test examples
_engine = ClusteringEngine()


@st.composite
def article_strategy(draw):
    """Generate a random Article with a plausible headline."""
    ticker = draw(st.sampled_from(TICKERS))
    theme_hint = draw(st.sampled_from(list(_THEME_HEADLINES.keys())))
    headline = draw(
        st.one_of(
            st.just(_THEME_HEADLINES[theme_hint]),
            st.text(
                alphabet=st.characters(whitelist_categories=("Lu", "Ll", "Nd", "Zs")),
                min_size=5,
                max_size=100,
            ),
        )
    )
    body = draw(st.text(min_size=0, max_size=200))
    url_suffix = draw(st.integers(min_value=0, max_value=10_000))
    url = f"https://example.com/article/{url_suffix}"
    article_id = hashlib.sha256(f"{ticker}{url}".encode()).hexdigest()
    return Article(
        id=article_id,
        ticker=ticker,
        source="Reuters",
        headline=headline,
        body_snippet=body,
        published_at=datetime(2024, 1, 1, tzinfo=timezone.utc),
        url=url,
    )


@given(articles=st.lists(article_strategy(), min_size=1, max_size=15))
@settings(max_examples=50, deadline=None)
def test_property5_theme_assignment_completeness(articles: list[Article]):
    """**Property 5: Theme assignment completeness**

    For any article processed by the Clustering_Engine, the article SHALL be
    assigned to exactly one Theme from the set
    {Policy, Orders/Backlog, Earnings, Macro, Competition, Insufficient Data},
    and no article SHALL have a null or unknown theme after processing.

    **Validates: Requirements 2.1, 2.4**
    """
    engine = _engine
    result = engine.classify(articles)

    for article in result:
        assert article.theme is not None, (
            f"Article {article.id!r} has null theme after classify"
        )
        assert article.theme in _ALLOWED_THEMES, (
            f"Article {article.id!r} has unknown theme {article.theme!r}"
        )


@st.composite
def grouped_articles_strategy(draw):
    """Generate articles grouped by (ticker, theme) with controlled counts."""
    ticker = draw(st.sampled_from(TICKERS))
    theme = draw(st.sampled_from(THEMES))
    # Deliberately generate groups with count < 5 to test the guard
    count = draw(st.integers(min_value=0, max_value=4))
    articles = make_articles_for_theme(ticker, theme, count)
    return ticker, theme, articles


@given(group=grouped_articles_strategy())
@settings(max_examples=50, deadline=None)
def test_property6_keyword_extraction_insufficient_data_guard(group):
    """**Property 6: Keyword extraction insufficient-data guard**

    For any (ticker, theme) pair where the article count is fewer than 5,
    the Clustering_Engine SHALL return "Insufficient Data" rather than a
    keyword list, and SHALL NOT return a non-empty keyword list for that pair.

    **Validates: Requirements 2.4**
    """
    ticker, theme, articles = group
    engine = _engine

    if not articles:
        # No articles → no entry in result; guard trivially satisfied
        result = engine.extract_keywords(articles)
        assert ticker not in result or theme not in result.get(ticker, {})
        return

    result = engine.extract_keywords(articles)

    # The group has < 5 articles, so it must return INSUFFICIENT_DATA
    assert ticker in result, f"Ticker {ticker!r} missing from result"
    assert theme in result[ticker], f"Theme {theme!r} missing from result[{ticker!r}]"
    value = result[ticker][theme]
    assert value == INSUFFICIENT_DATA, (
        f"Expected 'Insufficient Data' for ({ticker}, {theme}) with {len(articles)} articles, "
        f"got {value!r}"
    )
    # Must NOT return a non-empty keyword list
    assert not isinstance(value, list), (
        f"Got a keyword list instead of 'Insufficient Data' for ({ticker}, {theme})"
    )
