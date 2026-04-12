"""NewsCollector: collects and backfills news from multiple configurable sources."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field

from collector.client import CollectorAuthError, CollectorClient, CollectorFetchError
from models import NewsRecord
from normaliser.normaliser import Normaliser
from store.raw_payload_store import RawPayloadStore
from store.store import Store

logger = logging.getLogger("collector.news")


@dataclass
class NewsSourceConfig:
    name: str  # e.g. "bloomberg", "reuters", "ft"
    base_url: str
    max_lookback_days: int = 90


class NewsCollector:
    def __init__(
        self,
        client: CollectorClient,
        raw_store: RawPayloadStore,
        normaliser: Normaliser,
        store: Store,
        sources: list[NewsSourceConfig],
    ) -> None:
        self._client = client
        self._raw_store = raw_store
        self._normaliser = normaliser
        self._store = store
        self._sources = sources

    def _collect_from_source(
        self,
        source: NewsSourceConfig,
        params: dict,
        job_id: str,
    ) -> list[NewsRecord]:
        try:
            raw = self._client.fetch(source.base_url, params=params)
        except CollectorAuthError:
            logger.error("Auth error fetching news from source=%s", source.name)
            return []
        except CollectorFetchError:
            logger.warning("Fetch error fetching news from source=%s", source.name)
            return []

        ref = self._raw_store.put("news", f"{job_id}_{source.name}", json.dumps(raw))

        results: list[NewsRecord] = []
        for article in raw.get("articles", []):
            record = self._normaliser.normalise_news(article, raw_payload_ref=ref)
            if record is None:
                continue
            written = self._store.write_news([record])
            if written > 0:
                results.append(record)
        return results

    def collect(self, queries: list[str], job_id: str) -> list[NewsRecord]:
        """Collect news from all configured sources for the given query terms."""
        all_records: list[NewsRecord] = []
        for source in self._sources:
            params = {"q": " ".join(queries)}
            all_records.extend(self._collect_from_source(source, params, job_id))
        return all_records

    def backfill(self, queries: list[str], job_id: str) -> list[NewsRecord]:
        """Backfill historical news up to each source's max_lookback_days."""
        all_records: list[NewsRecord] = []
        for source in self._sources:
            params = {"q": " ".join(queries), "lookbackDays": source.max_lookback_days}
            all_records.extend(self._collect_from_source(source, params, job_id))
        return all_records
