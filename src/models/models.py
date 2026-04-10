"""Data models for the Dongfang / LONGi pair trade dashboard."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime


@dataclass
class Article:
    """A news article fetched from a financial news source."""

    id: str                        # SHA-256(ticker + url)
    ticker: str                    # "1072.HK" | "601012.SH"
    source: str                    # "Reuters" | "Bloomberg" | "Caixin" | "财联社"
    headline: str
    body_snippet: str
    published_at: datetime         # UTC
    url: str
    theme: str | None = None       # assigned by ClusteringEngine
    sentiment_score: float | None = None  # assigned by SentimentScorer


@dataclass
class PriceRow:
    """A single day of OHLCV price data for a ticker."""

    date: date
    ticker: str
    open: float
    high: float
    low: float
    close: float
    volume: int
    imputed: bool = False


@dataclass
class MacroSeries:
    """A single observation in a macro indicator time series."""

    indicator: str        # "electricity_growth" | "uhv_investment" | "solar_asp"
    period: date          # month-start or quarter-start
    value: float
    unit: str             # "%" | "CNY_bn" | "USD/W"
    stale: bool = False
    last_fetch_date: datetime = field(default_factory=datetime.utcnow)


@dataclass
class Event:
    """A calendar event used for chart annotations."""

    date: date
    label: str            # e.g. "Earnings Release", "Policy Announcement"
    ticker: str


@dataclass
class WeeklySentiment:
    """Aggregated weekly sentiment for a ticker."""

    week_start: date
    ticker: str
    mean_sentiment: float
    article_count: int


@dataclass
class CorrelationResult:
    """Pearson correlation between weekly sentiment and price returns at a given lag."""

    ticker: str
    lag_weeks: int        # 0, 1, or 2
    pearson_r: float
