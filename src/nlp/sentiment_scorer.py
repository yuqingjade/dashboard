"""Sentiment scoring using FinBERT for financial news articles."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Any

import pandas as pd
from scipy.stats import pearsonr

from src.models.models import Article, CorrelationResult

logger = logging.getLogger(__name__)


class SentimentScorer:
    """Assigns sentiment scores to articles and computes correlations with price returns."""

    def __init__(self, model: Any | None = None):
        """
        Initialize the sentiment scorer.

        Args:
            model: Optional pre-loaded FinBERT model/pipeline for testing.
                   If None, will lazy-load the model on first use.
        """
        self._model = model
        self._model_loaded = model is not None

    def _load_model(self) -> Any:
        """Lazy-load the FinBERT model."""
        if not self._model_loaded:
            from transformers import pipeline

            logger.info("Loading FinBERT model (ProsusAI/finbert)...")
            self._model = pipeline(
                "sentiment-analysis",
                model="ProsusAI/finbert",
                tokenizer="ProsusAI/finbert",
            )
            self._model_loaded = True
        return self._model

    def score_article(self, article: Article) -> float:
        """
        Score a single article using FinBERT.

        Maps FinBERT labels to scores:
        - positive → +confidence
        - negative → -confidence
        - neutral → 0.0

        Args:
            article: The article to score

        Returns:
            Sentiment score in [-1.0, +1.0]

        Raises:
            Exception: If FinBERT inference fails
        """
        model = self._load_model()

        # Combine headline and body for scoring
        text = f"{article.headline}. {article.body_snippet}"

        # Run FinBERT inference
        result = model(text[:512])[0]  # FinBERT has 512 token limit
        label = result["label"].lower()
        confidence = result["score"]

        # Map label to score
        if label == "positive":
            score = confidence
        elif label == "negative":
            score = -confidence
        else:  # neutral
            score = 0.0

        # Clamp to [-1.0, +1.0] to ensure invariant
        score = max(-1.0, min(1.0, score))

        return score

    def aggregate_weekly(self, articles: list[Article]) -> pd.DataFrame:
        """
        Aggregate article-level scores into weekly mean sentiment per ticker.

        Uses recency weighting within each ISO week: weight = (day_of_week + 1)
        where day_of_week is 0=Monday...6=Sunday. Weights are normalized to sum to 1.

        Articles that fail scoring are logged and excluded.

        Args:
            articles: List of articles to aggregate

        Returns:
            DataFrame with columns: week_start, ticker, mean_sentiment
        """
        scored_rows = []

        for article in articles:
            try:
                score = self.score_article(article)
                # Compute recency weight: day_of_week + 1 (Mon=1, ..., Sun=7)
                day_of_week = article.published_at.weekday()  # 0=Monday, 6=Sunday
                weight = day_of_week + 1
                scored_rows.append({
                    "ticker": article.ticker,
                    "published_at": article.published_at,
                    "score": score,
                    "weight": weight,
                })
            except Exception as exc:
                logger.error(
                    "Sentiment scoring failed",
                    extra={"article_id": article.id, "error": str(exc)},
                )

        if not scored_rows:
            return pd.DataFrame(columns=["week_start", "ticker", "mean_sentiment"])

        df = pd.DataFrame(scored_rows)
        df["published_at"] = pd.to_datetime(df["published_at"], utc=True)

        # Compute ISO week start (Monday) for each article
        df["week_start"] = df["published_at"].dt.to_period("W-SUN").dt.start_time.dt.date

        # Compute recency-weighted mean per (week_start, ticker)
        def weighted_mean(group: pd.DataFrame) -> float:
            weights = group["weight"]
            scores = group["score"]
            return float((scores * weights).sum() / weights.sum())

        result = (
            df.groupby(["week_start", "ticker"])
            .apply(weighted_mean, include_groups=False)
            .reset_index()
        )
        result.columns = ["week_start", "ticker", "mean_sentiment"]

        return result

    def compute_correlation(
        self,
        sentiment_df: pd.DataFrame,
        price_df: pd.DataFrame,
    ) -> list[CorrelationResult]:
        """
        Compute Pearson correlation between weekly sentiment and weekly price returns
        at lags 0, 1, and 2 weeks.

        Args:
            sentiment_df: DataFrame with columns week_start, ticker, mean_sentiment
            price_df: DataFrame with columns date, ticker, close (daily price data)

        Returns:
            List of CorrelationResult for each (ticker, lag) combination
        """
        results = []

        # Compute weekly price returns from daily price data
        price_df = price_df.copy()
        price_df["date"] = pd.to_datetime(price_df["date"])
        price_df = price_df.sort_values(["ticker", "date"])

        # Get weekly close prices (last close of each ISO week)
        price_df["week_start"] = (
            price_df["date"].dt.to_period("W-SUN").dt.start_time.dt.date
        )
        weekly_price = (
            price_df.groupby(["week_start", "ticker"])["close"]
            .last()
            .reset_index()
        )
        weekly_price = weekly_price.sort_values(["ticker", "week_start"])

        # Compute weekly returns: pct_change within each ticker
        weekly_price["weekly_return"] = weekly_price.groupby("ticker")["close"].pct_change()

        tickers = sentiment_df["ticker"].unique()

        for ticker in tickers:
            sent = (
                sentiment_df[sentiment_df["ticker"] == ticker]
                .sort_values("week_start")
                .set_index("week_start")["mean_sentiment"]
            )
            ret = (
                weekly_price[weekly_price["ticker"] == ticker]
                .sort_values("week_start")
                .set_index("week_start")["weekly_return"]
            )

            for lag in [0, 1, 2]:
                # Shift price returns by lag weeks (sentiment leads price)
                ret_shifted = ret.shift(-lag)

                # Align on common index
                aligned = pd.DataFrame({"sentiment": sent, "returns": ret_shifted}).dropna()

                if len(aligned) < 2:
                    logger.warning(
                        "Insufficient data for correlation",
                        extra={"ticker": ticker, "lag": lag, "n": len(aligned)},
                    )
                    continue

                # Skip if either series is constant (pearsonr undefined)
                if aligned["sentiment"].std() == 0 or aligned["returns"].std() == 0:
                    logger.warning(
                        "Constant series; skipping correlation",
                        extra={"ticker": ticker, "lag": lag},
                    )
                    continue

                r, _ = pearsonr(aligned["sentiment"], aligned["returns"])
                results.append(CorrelationResult(ticker=ticker, lag_weeks=lag, pearson_r=r))

        return results
