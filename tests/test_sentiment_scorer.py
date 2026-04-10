"""Tests for SentimentScorer: unit tests and property-based tests."""

from __future__ import annotations

from datetime import datetime, timezone, timedelta
from unittest.mock import MagicMock

import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.stats import pearsonr

from src.models.models import Article, CorrelationResult
from src.nlp.sentiment_scorer import SentimentScorer


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_article(
    ticker: str = "1072.HK",
    headline: str = "Test headline",
    body: str = "Test body",
    published_at: datetime | None = None,
    article_id: str = "test-id",
) -> Article:
    if published_at is None:
        published_at = datetime(2024, 1, 15, 12, 0, 0, tzinfo=timezone.utc)
    return Article(
        id=article_id,
        ticker=ticker,
        source="Reuters",
        headline=headline,
        body_snippet=body,
        published_at=published_at,
        url=f"https://example.com/{article_id}",
    )


def make_mock_model(label: str, score: float) -> MagicMock:
    """Create a mock FinBERT pipeline that returns a fixed label and score."""
    mock = MagicMock()
    mock.return_value = [{"label": label, "score": score}]
    return mock


# ---------------------------------------------------------------------------
# Unit tests: FinBERT label mapping
# ---------------------------------------------------------------------------

class TestScoreArticle:
    def test_positive_label_returns_positive_score(self):
        model = make_mock_model("positive", 0.9)
        scorer = SentimentScorer(model=model)
        article = make_article()
        score = scorer.score_article(article)
        assert score == pytest.approx(0.9)

    def test_negative_label_returns_negative_score(self):
        model = make_mock_model("negative", 0.8)
        scorer = SentimentScorer(model=model)
        article = make_article()
        score = scorer.score_article(article)
        assert score == pytest.approx(-0.8)

    def test_neutral_label_returns_zero(self):
        model = make_mock_model("neutral", 0.95)
        scorer = SentimentScorer(model=model)
        article = make_article()
        score = scorer.score_article(article)
        assert score == pytest.approx(0.0)

    def test_score_within_bounds_positive(self):
        model = make_mock_model("positive", 1.0)
        scorer = SentimentScorer(model=model)
        score = scorer.score_article(make_article())
        assert -1.0 <= score <= 1.0

    def test_score_within_bounds_negative(self):
        model = make_mock_model("negative", 1.0)
        scorer = SentimentScorer(model=model)
        score = scorer.score_article(make_article())
        assert -1.0 <= score <= 1.0

    def test_uppercase_label_handled(self):
        """FinBERT may return uppercase labels; ensure case-insensitive handling."""
        model = make_mock_model("POSITIVE", 0.7)
        scorer = SentimentScorer(model=model)
        score = scorer.score_article(make_article())
        assert score == pytest.approx(0.7)


# ---------------------------------------------------------------------------
# Unit test: correlation lag matches manual calculation
# ---------------------------------------------------------------------------

class TestComputeCorrelation:
    def _make_sentiment_df(self, weeks: list[str], scores: list[float], ticker: str = "1072.HK") -> pd.DataFrame:
        from datetime import date
        return pd.DataFrame({
            "week_start": [date.fromisoformat(w) for w in weeks],
            "ticker": ticker,
            "mean_sentiment": scores,
        })

    def _make_price_df(self, dates: list[str], closes: list[float], ticker: str = "1072.HK") -> pd.DataFrame:
        from datetime import date
        return pd.DataFrame({
            "date": [date.fromisoformat(d) for d in dates],
            "ticker": ticker,
            "close": closes,
        })

    def test_correlation_lag0_matches_scipy(self):
        """Pearson r at lag 0 should match scipy.stats.pearsonr directly."""
        # 6 weeks of data
        weeks = [
            "2024-01-01", "2024-01-08", "2024-01-15",
            "2024-01-22", "2024-01-29", "2024-02-05",
        ]
        sentiments = [0.5, -0.3, 0.8, -0.1, 0.6, -0.4]

        # Daily prices: one per week (Monday of each week)
        dates = [
            "2024-01-01", "2024-01-08", "2024-01-15",
            "2024-01-22", "2024-01-29", "2024-02-05",
        ]
        closes = [100.0, 102.0, 99.0, 105.0, 103.0, 108.0]

        sentiment_df = self._make_sentiment_df(weeks, sentiments)
        price_df = self._make_price_df(dates, closes)

        scorer = SentimentScorer(model=MagicMock())
        results = scorer.compute_correlation(sentiment_df, price_df)

        lag0 = next(r for r in results if r.lag_weeks == 0)

        # Compute expected: weekly returns from closes
        returns = pd.Series(closes).pct_change().dropna().values
        # Align: sentiment[1:] vs returns (since returns start at index 1)
        sent_aligned = sentiments[1:]
        expected_r, _ = pearsonr(sent_aligned, returns)

        assert lag0.pearson_r == pytest.approx(expected_r, abs=1e-6)

    def test_correlation_result_has_all_lags(self):
        """compute_correlation should return results for lags 0, 1, 2."""
        weeks = [
            "2024-01-01", "2024-01-08", "2024-01-15",
            "2024-01-22", "2024-01-29", "2024-02-05",
        ]
        sentiments = [0.5, -0.3, 0.8, -0.1, 0.6, -0.4]
        dates = [
            "2024-01-01", "2024-01-08", "2024-01-15",
            "2024-01-22", "2024-01-29", "2024-02-05",
        ]
        closes = [100.0, 102.0, 99.0, 105.0, 103.0, 108.0]

        sentiment_df = self._make_sentiment_df(weeks, sentiments)
        price_df = self._make_price_df(dates, closes)

        scorer = SentimentScorer(model=MagicMock())
        results = scorer.compute_correlation(sentiment_df, price_df)

        lags = {r.lag_weeks for r in results}
        assert {0, 1, 2}.issubset(lags)

    def test_correlation_ticker_field_correct(self):
        """CorrelationResult.ticker should match the input ticker."""
        weeks = ["2024-01-01", "2024-01-08", "2024-01-15",
                 "2024-01-22", "2024-01-29", "2024-02-05"]
        sentiments = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
        dates = ["2024-01-01", "2024-01-08", "2024-01-15",
                 "2024-01-22", "2024-01-29", "2024-02-05"]
        closes = [100.0, 101.0, 102.0, 103.0, 104.0, 105.0]

        sentiment_df = self._make_sentiment_df(weeks, sentiments, ticker="601012.SH")
        price_df = self._make_price_df(dates, closes, ticker="601012.SH")

        scorer = SentimentScorer(model=MagicMock())
        results = scorer.compute_correlation(sentiment_df, price_df)

        for r in results:
            assert r.ticker == "601012.SH"


# ---------------------------------------------------------------------------
# Property 2: score_article always returns value in [-1.0, +1.0]
# Feature: dongfang-longi-dashboard, Property 2: Sentiment score range invariant
# Validates: Requirements 3.1, 3.2
# ---------------------------------------------------------------------------

@st.composite
def article_and_finbert_output(draw):
    """Generate a random Article with varying text and a random FinBERT (label, confidence) pair."""
    headline = draw(st.text(min_size=0, max_size=200))
    body = draw(st.text(min_size=0, max_size=500))
    label = draw(st.sampled_from(["positive", "negative", "neutral",
                                   "POSITIVE", "NEGATIVE", "NEUTRAL"]))
    confidence = draw(st.floats(min_value=0.0, max_value=1.0, allow_nan=False))
    article = make_article(headline=headline, body=body)
    return article, label, confidence


@given(article_and_finbert_output())
@settings(max_examples=100)
def test_property2_score_article_range_invariant(article_and_output):
    """
    **Validates: Requirements 3.1, 3.2**

    Property 2: score_article always returns a value in [-1.0, +1.0]
    for any article text and FinBERT output label and confidence.
    """
    # Feature: dongfang-longi-dashboard, Property 2: Sentiment score range invariant
    article, label, confidence = article_and_output
    mock_model = MagicMock()
    mock_model.return_value = [{"label": label, "score": confidence}]

    scorer = SentimentScorer(model=mock_model)
    score = scorer.score_article(article)

    assert -1.0 <= score <= 1.0, (
        f"score_article returned {score} for label={label}, confidence={confidence}"
    )


# ---------------------------------------------------------------------------
# Property 3: aggregate_weekly equals recency-weighted mean
# Validates: Requirements 3.3
# ---------------------------------------------------------------------------

@st.composite
def articles_in_same_week(draw):
    """Generate 1-7 articles all within the same ISO week with distinct days."""
    # Pick a Monday as week start
    base = datetime(2024, 1, 1, tzinfo=timezone.utc)  # Monday
    n = draw(st.integers(min_value=1, max_value=7))
    days = draw(st.lists(
        st.integers(min_value=0, max_value=6),
        min_size=n, max_size=n, unique=True,
    ))
    ticker = draw(st.sampled_from(["1072.HK", "601012.SH"]))
    scores = draw(st.lists(
        st.floats(min_value=-1.0, max_value=1.0, allow_nan=False, allow_infinity=False),
        min_size=n, max_size=n,
    ))
    articles = []
    for i, (day, score) in enumerate(zip(days, scores)):
        pub = base + timedelta(days=day, hours=9)
        a = make_article(
            ticker=ticker,
            published_at=pub,
            article_id=f"art-{i}",
        )
        a.sentiment_score = score
        articles.append((a, score, day))
    return articles, ticker


@given(articles_in_same_week())
@settings(max_examples=100)
def test_property3_aggregate_weekly_recency_weighted(articles_and_ticker):
    """
    **Validates: Requirements 3.3**

    Property 3: aggregate_weekly result equals recency-weighted mean;
    more recent articles get strictly higher weight.
    """
    articles_with_meta, ticker = articles_and_ticker
    articles = []
    expected_scores = []
    expected_weights = []

    for article, score, day_of_week in articles_with_meta:
        # Mock model returns the pre-assigned score
        articles.append(article)
        expected_scores.append(score)
        expected_weights.append(day_of_week + 1)  # weight = day_of_week + 1

    # Build mock model that returns scores in order
    call_count = [0]
    def mock_call(text, **kwargs):
        idx = call_count[0]
        call_count[0] += 1
        s = expected_scores[idx]
        if s > 0:
            return [{"label": "positive", "score": s}]
        elif s < 0:
            return [{"label": "negative", "score": -s}]
        else:
            return [{"label": "neutral", "score": 0.0}]

    mock_model = MagicMock(side_effect=mock_call)
    scorer = SentimentScorer(model=mock_model)

    result_df = scorer.aggregate_weekly(articles)

    assert len(result_df) == 1, "Expected exactly one week-ticker row"
    row = result_df.iloc[0]

    # Compute expected weighted mean
    total_weight = sum(expected_weights)
    expected_mean = sum(s * w for s, w in zip(expected_scores, expected_weights)) / total_weight

    assert row["mean_sentiment"] == pytest.approx(expected_mean, abs=1e-6), (
        f"Expected {expected_mean}, got {row['mean_sentiment']}"
    )
    assert row["ticker"] == ticker


# ---------------------------------------------------------------------------
# Property 8: Pearson r at lag k equals scipy.stats.pearsonr shifted by k weeks
# Validates: Requirements 3.6
# ---------------------------------------------------------------------------

@st.composite
def sentiment_and_price_series(draw):
    """Generate aligned weekly sentiment and price return series."""
    n = draw(st.integers(min_value=5, max_value=20))
    sentiments = draw(st.lists(
        st.floats(min_value=-1.0, max_value=1.0, allow_nan=False, allow_infinity=False),
        min_size=n, max_size=n,
    ))
    # Price returns: small floats
    returns = draw(st.lists(
        st.floats(min_value=-0.2, max_value=0.2, allow_nan=False, allow_infinity=False),
        min_size=n, max_size=n,
    ))
    lag = draw(st.integers(min_value=0, max_value=2))
    return sentiments, returns, lag, n


@given(sentiment_and_price_series())
@settings(max_examples=100)
def test_property8_correlation_lag_correctness(series_data):
    """
    **Validates: Requirements 3.6**

    Property 8: Pearson r at lag k equals scipy.stats.pearsonr of sentiment
    vs price-returns shifted by k weeks.
    """
    sentiments, returns, lag, n = series_data

    from datetime import date

    # Build weekly dates (Mondays)
    base = date(2024, 1, 1)
    weeks = [base + timedelta(weeks=i) for i in range(n)]

    sentiment_df = pd.DataFrame({
        "week_start": weeks,
        "ticker": "1072.HK",
        "mean_sentiment": sentiments,
    })

    # Build daily price data: one price per week (the Monday)
    # We need closes such that pct_change gives our desired returns
    closes = [100.0]
    for r in returns[1:]:
        closes.append(closes[-1] * (1 + r))

    price_df = pd.DataFrame({
        "date": weeks,
        "ticker": "1072.HK",
        "close": closes,
    })

    scorer = SentimentScorer(model=MagicMock())
    results = scorer.compute_correlation(sentiment_df, price_df)

    lag_result = next((r for r in results if r.lag_weeks == lag), None)
    if lag_result is None:
        # Insufficient data after alignment — skip
        return

    # Compute expected: align sentiment with returns shifted by lag
    sent_series = pd.Series(sentiments, index=weeks)
    # Weekly returns from closes
    close_series = pd.Series(closes, index=weeks)
    ret_series = close_series.pct_change()
    ret_shifted = ret_series.shift(-lag)

    aligned = pd.DataFrame({"s": sent_series, "r": ret_shifted}).dropna()
    if len(aligned) < 2:
        return  # Not enough data to compute correlation

    # Check for zero variance (constant series) — pearsonr is undefined; scorer skips these
    if aligned["s"].std() == 0 or aligned["r"].std() == 0:
        return

    expected_r, _ = pearsonr(aligned["s"], aligned["r"])

    assert lag_result.pearson_r == pytest.approx(expected_r, abs=1e-6), (
        f"lag={lag}: expected r={expected_r}, got r={lag_result.pearson_r}"
    )


# ---------------------------------------------------------------------------
# Task 6.4 Unit Tests
# ---------------------------------------------------------------------------

# test_sentiment_score_bounds: verify FinBERT label mapping produces scores in [-1, +1]
# Validates: Requirements 3.1, 3.2

@pytest.mark.parametrize("label,confidence,expected_sign", [
    ("positive", 0.0, 1),
    ("positive", 0.5, 1),
    ("positive", 1.0, 1),
    ("negative", 0.0, -1),
    ("negative", 0.5, -1),
    ("negative", 1.0, -1),
    ("neutral", 0.0, 0),
    ("neutral", 0.5, 0),
    ("neutral", 1.0, 0),
])
def test_sentiment_score_bounds(label, confidence, expected_sign):
    """
    Validates: Requirements 3.1, 3.2

    Verify FinBERT label mapping produces scores in [-1, +1] for all three
    labels (positive, negative, neutral) across various confidence values.
    """
    model = make_mock_model(label, confidence)
    scorer = SentimentScorer(model=model)
    score = scorer.score_article(make_article())

    # Score must always be within bounds
    assert -1.0 <= score <= 1.0, f"score {score} out of bounds for label={label}, confidence={confidence}"

    # Verify sign/value semantics
    if label == "positive":
        assert score == pytest.approx(confidence), f"positive label should map to +confidence"
    elif label == "negative":
        assert score == pytest.approx(-confidence), f"negative label should map to -confidence"
    else:  # neutral
        assert score == pytest.approx(0.0), f"neutral label should map to 0.0"


# test_correlation_lag: verify Pearson r at lag k matches manual calculation
# Validates: Requirement 3.6

@pytest.mark.parametrize("lag", [0, 1, 2])
def test_correlation_lag(lag):
    """
    Validates: Requirement 3.6

    Verify Pearson r at lag k matches manual scipy.stats.pearsonr calculation
    with the price-return series shifted by k weeks.
    """
    from datetime import date

    # 8 weeks of data — enough to have valid aligned pairs at all lags
    n = 8
    base = date(2024, 1, 1)  # Monday
    weeks = [base + timedelta(weeks=i) for i in range(n)]

    sentiments = [0.5, -0.3, 0.8, -0.1, 0.6, -0.4, 0.2, 0.7]
    # Closes chosen so pct_change returns are non-constant
    closes = [100.0, 103.0, 101.0, 106.0, 104.0, 109.0, 107.0, 112.0]

    sentiment_df = pd.DataFrame({
        "week_start": weeks,
        "ticker": "1072.HK",
        "mean_sentiment": sentiments,
    })
    price_df = pd.DataFrame({
        "date": weeks,
        "ticker": "1072.HK",
        "close": closes,
    })

    scorer = SentimentScorer(model=MagicMock())
    results = scorer.compute_correlation(sentiment_df, price_df)

    lag_result = next((r for r in results if r.lag_weeks == lag), None)
    assert lag_result is not None, f"No result found for lag={lag}"

    # Manual calculation: align sentiment with returns shifted by lag
    sent_series = pd.Series(sentiments, index=weeks)
    close_series = pd.Series(closes, index=weeks)
    ret_series = close_series.pct_change()
    ret_shifted = ret_series.shift(-lag)

    aligned = pd.DataFrame({"s": sent_series, "r": ret_shifted}).dropna()
    assert len(aligned) >= 2, "Not enough aligned data for manual calculation"

    expected_r, _ = pearsonr(aligned["s"], aligned["r"])

    assert lag_result.pearson_r == pytest.approx(expected_r, abs=1e-6), (
        f"lag={lag}: expected r={expected_r:.6f}, got r={lag_result.pearson_r:.6f}"
    )
