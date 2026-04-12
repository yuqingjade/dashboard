"""HKEX and SSE market collectors for real-time OHLCV data."""

from __future__ import annotations

import json
import logging
from typing import Optional

from collector.client import CollectorAuthError, CollectorClient, CollectorFetchError
from models import OHLCVRecord
from normaliser.normaliser import Normaliser
from store.raw_payload_store import RawPayloadStore

logger = logging.getLogger("collector")


class HKEXMarketCollector:
    def __init__(
        self,
        client: CollectorClient,
        raw_store: RawPayloadStore,
        normaliser: Normaliser,
        base_url: str = "https://api.hkex.example.com",
    ) -> None:
        self._client = client
        self._raw_store = raw_store
        self._normaliser = normaliser
        self._base_url = base_url

    def collect(self, tickers: list[str], job_id: str) -> list[OHLCVRecord]:
        records: list[OHLCVRecord] = []
        for ticker in tickers:
            try:
                raw = self._client.fetch(f"{self._base_url}/ohlcv", params={"ticker": ticker})
                self._raw_store.put("ohlcv", f"{job_id}_{ticker}", json.dumps(raw))
                result: Optional[OHLCVRecord] = self._normaliser.normalise_ohlcv(
                    raw, exchange="HKEX", source_job=job_id
                )
                if result is not None:
                    records.append(result)
            except CollectorAuthError:
                logger.error("Auth error fetching ticker=%s job_id=%s", ticker, job_id)
                raise
            except CollectorFetchError:
                logger.warning("Fetch error for ticker=%s job_id=%s, skipping", ticker, job_id)
        return records


class SSEMarketCollector:
    def __init__(
        self,
        client: CollectorClient,
        raw_store: RawPayloadStore,
        normaliser: Normaliser,
        base_url: str = "https://api.sse.example.com",
    ) -> None:
        self._client = client
        self._raw_store = raw_store
        self._normaliser = normaliser
        self._base_url = base_url

    def collect(self, tickers: list[str], job_id: str) -> list[OHLCVRecord]:
        records: list[OHLCVRecord] = []
        for ticker in tickers:
            try:
                raw = self._client.fetch(f"{self._base_url}/ohlcv", params={"ticker": ticker})
                self._raw_store.put("ohlcv", f"{job_id}_{ticker}", json.dumps(raw))
                result: Optional[OHLCVRecord] = self._normaliser.normalise_ohlcv(
                    raw, exchange="SSE", source_job=job_id
                )
                if result is not None:
                    records.append(result)
            except CollectorAuthError:
                logger.error("Auth error fetching ticker=%s job_id=%s", ticker, job_id)
                raise
            except CollectorFetchError:
                logger.warning("Fetch error for ticker=%s job_id=%s, skipping", ticker, job_id)
        return records
