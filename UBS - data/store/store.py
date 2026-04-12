"""Store class for writing OHLCV records with upsert-on-conflict semantics."""

from __future__ import annotations

import csv
import datetime
import io
import json
import logging
import uuid

from sqlalchemy import Engine, cast, insert, select
from sqlalchemy import Text as SAText

from models import OHLCVRecord, FilingRecord, NewsRecord
from store.db_models import OHLCVRow, UniverseMembershipRow, FilingRow, NewsArticleRow

logger = logging.getLogger(__name__)


class Store:
    def __init__(self, engine: Engine) -> None:
        self._engine = engine

    def write_ohlcv(self, records: list[OHLCVRecord]) -> int:
        """Insert OHLCV records, skipping duplicates on (exchange, ticker, ts, bar_type).

        Returns the number of records actually inserted.
        """
        if not records:
            return 0

        rows = [
            {
                "exchange": r.exchange,
                "ticker": r.ticker,
                "ts": r.timestamp,
                "bar_type": r.bar_type,
                "open": r.open,
                "high": r.high,
                "low": r.low,
                "close": r.close,
                "volume": r.volume,
                "source_job": uuid.UUID(r.source_job) if r.source_job else None,
            }
            for r in records
        ]

        stmt = insert(OHLCVRow).prefix_with("OR IGNORE")

        with self._engine.begin() as conn:
            result = conn.execute(stmt, rows)
            return result.rowcount

    def write_filing(self, records: list[FilingRecord]) -> int:
        """Insert filing records, skipping duplicates on (source_url, publication_ts).

        Returns the number of records actually inserted.
        """
        if not records:
            return 0

        rows = [
            {
                "filing_id": r.filing_id,
                "source_url": r.source_url,
                "publication_ts": r.publication_ts,
                "stock_code": r.stock_code,
                "filing_type": r.filing_type,
                "title": r.title,
                "full_text": r.full_text,
                "raw_payload_ref": r.raw_payload_ref,
                "sentiment": None,
            }
            for r in records
        ]

        stmt = insert(FilingRow).prefix_with("OR IGNORE")
        with self._engine.begin() as conn:
            result = conn.execute(stmt, rows)
            inserted = result.rowcount
            skipped = len(rows) - inserted
            if skipped > 0:
                for r in records:
                    logger.info(
                        "dedup: filing skipped",
                        extra={
                            "event": "filing_dedup",
                            "source_url": r.source_url,
                            "publication_ts": r.publication_ts,
                        },
                    )
            return inserted

    def write_news(self, records: list[NewsRecord]) -> int:
        """Insert news article records, skipping duplicates on (source_name, headline, publication_ts).

        Returns the number of records actually inserted.
        """
        if not records:
            return 0

        rows = [
            {
                "article_id": r.article_id,
                "source_name": r.source_name,
                "headline": r.headline,
                "publication_ts": r.publication_ts,
                "author": r.author,
                "body_text": r.body_text,
                "ticker_tags": r.ticker_tags,
                "raw_payload_ref": r.raw_payload_ref,
                "sentiment": None,
            }
            for r in records
        ]

        stmt = insert(NewsArticleRow).prefix_with("OR IGNORE")
        with self._engine.begin() as conn:
            result = conn.execute(stmt, rows)
            return result.rowcount

    def query_ohlcv(
        self,
        ticker: str,
        exchange: str,
        from_ts: int,
        to_ts: int,
        bar_type: str | None = None,
    ) -> list[OHLCVRecord]:
        """Return OHLCV records for ticker+exchange within [from_ts, to_ts], ordered by ts."""
        stmt = (
            select(OHLCVRow)
            .where(
                OHLCVRow.ticker == ticker,
                OHLCVRow.exchange == exchange,
                OHLCVRow.ts >= from_ts,
                OHLCVRow.ts <= to_ts,
            )
            .order_by(OHLCVRow.ts)
        )
        if bar_type is not None:
            stmt = stmt.where(OHLCVRow.bar_type == bar_type)

        with self._engine.connect() as conn:
            rows = conn.execute(stmt).fetchall()

        return [
            OHLCVRecord(
                exchange=row.exchange,
                ticker=row.ticker,
                timestamp=row.ts,
                open=row.open,
                high=row.high,
                low=row.low,
                close=row.close,
                volume=row.volume,
                bar_type=row.bar_type,
                source_job=str(row.source_job) if row.source_job else None,
            )
            for row in rows
        ]

    def query_filings(
        self,
        stock_code: str | None = None,
        filing_type: str | None = None,
        from_ts: int | None = None,
        to_ts: int | None = None,
    ) -> list[FilingRecord]:
        """Return filing records matching the given filters, ordered by publication_ts."""
        stmt = select(FilingRow).order_by(FilingRow.publication_ts)
        if stock_code is not None:
            stmt = stmt.where(FilingRow.stock_code == stock_code)
        if filing_type is not None:
            stmt = stmt.where(FilingRow.filing_type == filing_type)
        if from_ts is not None:
            stmt = stmt.where(FilingRow.publication_ts >= from_ts)
        if to_ts is not None:
            stmt = stmt.where(FilingRow.publication_ts <= to_ts)

        with self._engine.connect() as conn:
            rows = conn.execute(stmt).fetchall()

        return [
            FilingRecord(
                filing_id=row.filing_id,
                source_url=row.source_url,
                publication_ts=row.publication_ts,
                stock_code=row.stock_code,
                filing_type=row.filing_type,
                title=row.title,
                full_text=row.full_text,
                raw_payload_ref=row.raw_payload_ref,
            )
            for row in rows
        ]

    def query_news(
        self,
        ticker_tag: str | None = None,
        source_name: str | None = None,
        from_ts: int | None = None,
        to_ts: int | None = None,
    ) -> list[NewsRecord]:
        """Return news article records matching the given filters, ordered by publication_ts."""
        stmt = select(NewsArticleRow).order_by(NewsArticleRow.publication_ts)
        if source_name is not None:
            stmt = stmt.where(NewsArticleRow.source_name == source_name)
        if from_ts is not None:
            stmt = stmt.where(NewsArticleRow.publication_ts >= from_ts)
        if to_ts is not None:
            stmt = stmt.where(NewsArticleRow.publication_ts <= to_ts)
        if ticker_tag is not None:
            stmt = stmt.where(cast(NewsArticleRow.ticker_tags, SAText).contains(ticker_tag))

        with self._engine.connect() as conn:
            rows = conn.execute(stmt).fetchall()

        return [
            NewsRecord(
                article_id=row.article_id,
                source_name=row.source_name,
                headline=row.headline,
                publication_ts=row.publication_ts,
                author=row.author,
                body_text=row.body_text,
                ticker_tags=row.ticker_tags,
                raw_payload_ref=row.raw_payload_ref,
            )
            for row in rows
        ]

    def query_universe(
        self,
        universe_id: str,
        from_ts: int,
        to_ts: int,
    ) -> list[OHLCVRecord]:
        """Return OHLCV records for all tickers active in universe during [from_ts, to_ts].

        A ticker is active if:
          effective_from <= date(to_ts) AND (effective_to IS NULL OR effective_to >= date(from_ts))
        """
        from_date = datetime.date.fromtimestamp(from_ts / 1000)
        to_date = datetime.date.fromtimestamp(to_ts / 1000)

        membership_stmt = select(UniverseMembershipRow.ticker).where(
            UniverseMembershipRow.universe_id == universe_id,
            UniverseMembershipRow.effective_from <= to_date,
            (UniverseMembershipRow.effective_to == None)  # noqa: E711
            | (UniverseMembershipRow.effective_to >= from_date),
        )

        with self._engine.connect() as conn:
            tickers = [row.ticker for row in conn.execute(membership_stmt).fetchall()]

        if not tickers:
            return []

        ohlcv_stmt = (
            select(OHLCVRow)
            .where(
                OHLCVRow.ticker.in_(tickers),
                OHLCVRow.ts >= from_ts,
                OHLCVRow.ts <= to_ts,
            )
            .order_by(OHLCVRow.ticker, OHLCVRow.ts)
        )

        with self._engine.connect() as conn:
            rows = conn.execute(ohlcv_stmt).fetchall()

        return [
            OHLCVRecord(
                exchange=row.exchange,
                ticker=row.ticker,
                timestamp=row.ts,
                open=row.open,
                high=row.high,
                low=row.low,
                close=row.close,
                volume=row.volume,
                bar_type=row.bar_type,
                source_job=str(row.source_job) if row.source_job else None,
            )
            for row in rows
        ]

    # ------------------------------------------------------------------
    # Export helpers
    # ------------------------------------------------------------------

    @staticmethod
    def export_csv(records: list) -> bytes:
        """Serialize a list of Pydantic model instances to UTF-8 CSV bytes."""
        buf = io.StringIO()
        if not records:
            writer = csv.writer(buf)
            writer.writerow([])
            return buf.getvalue().encode()

        fieldnames = list(records[0].__class__.model_fields.keys())
        writer = csv.DictWriter(buf, fieldnames=fieldnames)
        writer.writeheader()
        for record in records:
            writer.writerow(record.model_dump())
        return buf.getvalue().encode()

    @staticmethod
    def export_json(records: list) -> bytes:
        """Serialize a list of Pydantic model instances to UTF-8 JSON bytes."""
        return json.dumps([r.model_dump() for r in records], default=str).encode()
