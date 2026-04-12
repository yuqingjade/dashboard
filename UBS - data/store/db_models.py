"""SQLAlchemy 2.0 ORM models for the market-data-intelligence store."""

from __future__ import annotations

import uuid
from decimal import Decimal
from typing import Optional

from sqlalchemy import BIGINT, DATE, FLOAT, INT, NUMERIC, TEXT, UUID, VARCHAR, JSON, PrimaryKeyConstraint, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from store.database import Base


class OHLCVRow(Base):
    __tablename__ = "ohlcv"

    exchange: Mapped[str] = mapped_column(VARCHAR(8), nullable=False)
    ticker: Mapped[str] = mapped_column(VARCHAR(16), nullable=False)
    ts: Mapped[int] = mapped_column(BIGINT, nullable=False)
    bar_type: Mapped[str] = mapped_column(VARCHAR(4), nullable=False)
    open: Mapped[Decimal] = mapped_column(NUMERIC(18, 6), nullable=False)
    high: Mapped[Decimal] = mapped_column(NUMERIC(18, 6), nullable=False)
    low: Mapped[Decimal] = mapped_column(NUMERIC(18, 6), nullable=False)
    close: Mapped[Decimal] = mapped_column(NUMERIC(18, 6), nullable=False)
    volume: Mapped[int] = mapped_column(BIGINT, nullable=False)
    source_job: Mapped[uuid.UUID | None] = mapped_column(UUID, nullable=True)

    __table_args__ = (
        PrimaryKeyConstraint("exchange", "ticker", "ts", "bar_type"),
    )


class CompletenessMetricRow(Base):
    __tablename__ = "completeness_metrics"

    instrument: Mapped[str] = mapped_column(VARCHAR(16), nullable=False)
    source: Mapped[str] = mapped_column(VARCHAR(64), nullable=False)
    date: Mapped[object] = mapped_column(DATE, nullable=False)
    expected: Mapped[int] = mapped_column(INT, nullable=False)
    received: Mapped[int] = mapped_column(INT, nullable=False)
    ratio: Mapped[float] = mapped_column(FLOAT, nullable=False)

    __table_args__ = (
        PrimaryKeyConstraint("instrument", "source", "date"),
    )


class UniverseMembershipRow(Base):
    __tablename__ = "universe_membership"

    universe_id: Mapped[str] = mapped_column(VARCHAR(32), nullable=False)
    ticker: Mapped[str] = mapped_column(VARCHAR(16), nullable=False)
    effective_from: Mapped[object] = mapped_column(DATE, nullable=False)
    effective_to: Mapped[object | None] = mapped_column(DATE, nullable=True)

    __table_args__ = (
        PrimaryKeyConstraint("universe_id", "ticker", "effective_from"),
    )


class BackfillJobRow(Base):
    __tablename__ = "backfill_jobs"

    job_id: Mapped[uuid.UUID] = mapped_column(UUID, primary_key=True)
    ticker: Mapped[str] = mapped_column(VARCHAR(16), nullable=False)
    source: Mapped[str] = mapped_column(VARCHAR(64), nullable=False)
    started_at: Mapped[int] = mapped_column(BIGINT, nullable=False)
    completed_at: Mapped[int | None] = mapped_column(BIGINT, nullable=True)
    records_written: Mapped[int | None] = mapped_column(INT, nullable=True)
    status: Mapped[str] = mapped_column(VARCHAR(16), nullable=False)


class FilingRow(Base):
    __tablename__ = "filings"

    filing_id: Mapped[str] = mapped_column(VARCHAR(36), primary_key=True)
    source_url: Mapped[str] = mapped_column(TEXT, nullable=False)
    publication_ts: Mapped[int] = mapped_column(BIGINT, nullable=False)
    stock_code: Mapped[str] = mapped_column(VARCHAR(16), nullable=False)
    filing_type: Mapped[str] = mapped_column(VARCHAR(64), nullable=False)
    title: Mapped[str] = mapped_column(TEXT, nullable=False)
    full_text: Mapped[str] = mapped_column(TEXT, nullable=False)
    raw_payload_ref: Mapped[Optional[str]] = mapped_column(TEXT, nullable=True)
    sentiment: Mapped[Optional[object]] = mapped_column(JSON, nullable=True)

    __table_args__ = (
        UniqueConstraint("source_url", "publication_ts"),
    )


class NewsArticleRow(Base):
    __tablename__ = "news_articles"

    article_id: Mapped[str] = mapped_column(VARCHAR(36), primary_key=True)
    source_name: Mapped[str] = mapped_column(VARCHAR(64), nullable=False)
    headline: Mapped[str] = mapped_column(TEXT, nullable=False)
    publication_ts: Mapped[int] = mapped_column(BIGINT, nullable=False)
    author: Mapped[Optional[str]] = mapped_column(TEXT, nullable=True)
    body_text: Mapped[str] = mapped_column(TEXT, nullable=False)
    ticker_tags: Mapped[object] = mapped_column(JSON, nullable=False)
    raw_payload_ref: Mapped[Optional[str]] = mapped_column(TEXT, nullable=True)
    sentiment: Mapped[Optional[object]] = mapped_column(JSON, nullable=True)

    __table_args__ = (
        UniqueConstraint("source_name", "headline", "publication_ts"),
    )


class PriceAnomalyRow(Base):
    __tablename__ = "price_anomalies"

    id: Mapped[int] = mapped_column(INT, primary_key=True, autoincrement=True)
    instrument: Mapped[str] = mapped_column(VARCHAR(16), nullable=False)
    timestamp: Mapped[int] = mapped_column(BIGINT, nullable=False)
    prior_close: Mapped[Decimal] = mapped_column(NUMERIC(18, 6), nullable=False)
    current_close: Mapped[Decimal] = mapped_column(NUMERIC(18, 6), nullable=False)
    pct_change: Mapped[float] = mapped_column(FLOAT, nullable=False)
    flagged: Mapped[bool] = mapped_column(nullable=False, default=True)
    confirmed_by_operator: Mapped[bool] = mapped_column(nullable=False, default=False)
