"""Normaliser for raw OHLCV source dicts into OHLCVRecord."""

from __future__ import annotations

import logging
from decimal import Decimal, InvalidOperation
from typing import Optional

from models import FilingRecord, NewsRecord, OHLCVRecord

logger = logging.getLogger("normaliser")

_VALID_EXCHANGES = {"HKEX", "SSE"}
_VALID_BAR_TYPES = {"tick", "1m", "1d"}
_REQUIRED_FIELDS = ("ticker", "timestamp", "open", "high", "low", "close", "volume", "bar_type")


class Normaliser:
    def normalise_ohlcv(
        self,
        raw: dict,
        exchange: str,
        source_job: Optional[str] = None,
    ) -> Optional[OHLCVRecord]:
        # Validate exchange
        if exchange not in _VALID_EXCHANGES:
            logger.warning("Invalid exchange '%s' (source_job=%s)", exchange, source_job)
            return None

        # Validate required fields present and non-null
        for field in _REQUIRED_FIELDS:
            if field not in raw or raw[field] is None:
                logger.warning("Missing or null field '%s' (source_job=%s)", field, source_job)
                return None

        # Validate bar_type
        if raw["bar_type"] not in _VALID_BAR_TYPES:
            logger.warning("Invalid bar_type '%s' (source_job=%s)", raw["bar_type"], source_job)
            return None

        # Validate numeric fields are positive Decimals
        for field in ("open", "high", "low", "close"):
            try:
                value = Decimal(str(raw[field]))
            except (InvalidOperation, TypeError):
                logger.warning("Non-numeric field '%s' (source_job=%s)", field, source_job)
                return None
            if value <= 0:
                logger.warning("Non-positive field '%s'=%s (source_job=%s)", field, value, source_job)
                return None

        return OHLCVRecord(
            exchange=exchange,
            ticker=raw["ticker"],
            timestamp=int(raw["timestamp"]),
            open=Decimal(str(raw["open"])),
            high=Decimal(str(raw["high"])),
            low=Decimal(str(raw["low"])),
            close=Decimal(str(raw["close"])),
            volume=int(raw["volume"]),
            bar_type=raw["bar_type"],
            source_job=source_job,
        )

    _FILING_REQUIRED = ("filing_id", "source_url", "publication_ts", "stock_code", "filing_type", "title", "full_text")

    def normalise_filing(
        self,
        raw: dict,
        raw_payload_ref: str | None = None,
    ) -> FilingRecord | None:
        for field in self._FILING_REQUIRED:
            if field == "publication_ts":
                val = raw.get(field)
                if not isinstance(val, int) or val <= 0:
                    logger.warning("Missing or invalid field '%s' in filing", field)
                    return None
            else:
                val = raw.get(field)
                if not val or not isinstance(val, str):
                    logger.warning("Missing or invalid field '%s' in filing", field)
                    return None

        return FilingRecord(
            filing_id=raw["filing_id"],
            source_url=raw["source_url"],
            publication_ts=raw["publication_ts"],
            stock_code=raw["stock_code"],
            filing_type=raw["filing_type"],
            title=raw["title"],
            full_text=raw["full_text"],
            raw_payload_ref=raw_payload_ref,
        )

    _NEWS_REQUIRED = ("article_id", "source_name", "headline", "publication_ts", "body_text", "ticker_tags")

    def normalise_news(
        self,
        raw: dict,
        raw_payload_ref: str | None = None,
    ) -> NewsRecord | None:
        for field in self._NEWS_REQUIRED:
            if field == "publication_ts":
                val = raw.get(field)
                if not isinstance(val, int) or val <= 0:
                    logger.warning("Missing or invalid field '%s' in news", field)
                    return None
            elif field == "ticker_tags":
                val = raw.get(field)
                if not isinstance(val, list):
                    logger.warning("Missing or invalid field '%s' in news", field)
                    return None
            else:
                val = raw.get(field)
                if not val or not isinstance(val, str):
                    logger.warning("Missing or invalid field '%s' in news", field)
                    return None

        return NewsRecord(
            article_id=raw["article_id"],
            source_name=raw["source_name"],
            headline=raw["headline"],
            publication_ts=raw["publication_ts"],
            author=raw.get("author"),
            body_text=raw["body_text"],
            ticker_tags=raw["ticker_tags"],
            raw_payload_ref=raw_payload_ref,
        )

    def compute_sector_index(self, constituents: list[dict]) -> Decimal:
        """Market-cap-weighted average closing price over a Sector_Universe.

        Args:
            constituents: list of dicts with 'close' and 'market_cap' keys.

        Returns:
            sum(close_i * mktcap_i) / sum(mktcap_i) as Decimal.

        Raises:
            ValueError: if constituents is empty or any market_cap <= 0.
        """
        if not constituents:
            raise ValueError("constituents must not be empty")

        weighted_sum = Decimal(0)
        total_mktcap = Decimal(0)

        for c in constituents:
            close = Decimal(str(c["close"]))
            mktcap = Decimal(str(c["market_cap"]))
            if mktcap <= 0:
                raise ValueError(f"market_cap must be > 0, got {mktcap}")
            weighted_sum += close * mktcap
            total_mktcap += mktcap

        return weighted_sum / total_mktcap
