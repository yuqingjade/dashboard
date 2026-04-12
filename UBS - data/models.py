"""Shared Pydantic v2 models for the market-data-intelligence system."""

from __future__ import annotations

from decimal import Decimal
from typing import Literal, Optional

from pydantic import BaseModel


class OHLCVRecord(BaseModel):
    exchange: str
    ticker: str
    timestamp: int  # Unix milliseconds
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    volume: int
    bar_type: Literal["tick", "1m", "1d"]
    source_job: Optional[str] = None


class FilingRecord(BaseModel):
    filing_id: str  # UUID
    source_url: str
    publication_ts: int  # Unix milliseconds
    stock_code: str
    filing_type: str
    title: str
    full_text: str
    raw_payload_ref: Optional[str] = None


class NewsRecord(BaseModel):
    article_id: str  # UUID
    source_name: str
    headline: str
    publication_ts: int
    author: Optional[str] = None
    body_text: str
    ticker_tags: list[str]
    raw_payload_ref: Optional[str] = None


class CollectorJob(BaseModel):
    job_id: str
    job_type: Literal["ohlcv_realtime", "ohlcv_backfill", "filing", "news"]
    instruments: list[str]
    date_range: Optional[dict] = None
    source: str


class CollectorError(BaseModel):
    source: str
    timestamp: str  # ISO8601
    raw_payload: str
    reason: str
    retries: int


class CollectorResult(BaseModel):
    job_id: str
    records_fetched: int
    records_failed: int
    errors: list[CollectorError]
    completed_at: str  # ISO8601


class SentimentRequest(BaseModel):
    document_id: str
    document_type: Literal["filing", "news"]
    text: str
    model_version: str


class EntityScore(BaseModel):
    ticker: str
    score: float  # [-1.0, 1.0]


class SentimentResult(BaseModel):
    document_id: str
    document_type: Literal["filing", "news"]
    overall_score: float  # [-1.0, 1.0]
    entity_scores: list[EntityScore]
    model_version: str
    scored_at: int  # Unix milliseconds


class CompletenessMetric(BaseModel):
    instrument: str
    source: str
    date: str  # ISO8601 date
    expected: int
    received: int
    ratio: float  # received / expected


class PriceAnomaly(BaseModel):
    instrument: str
    timestamp: int
    prior_close: Decimal
    current_close: Decimal
    pct_change: float
    flagged: bool
    confirmed_by_operator: bool
