"""HKEXFilingCollector: polls HKEX disclosure platform for new filings."""

from __future__ import annotations

import json
import logging
from datetime import date

from collector.client import CollectorAuthError, CollectorClient, CollectorFetchError
from models import FilingRecord
from normaliser.normaliser import Normaliser
from store.raw_payload_store import RawPayloadStore
from store.store import Store

logger = logging.getLogger("collector")


class HKEXFilingCollector:
    def __init__(
        self,
        client: CollectorClient,
        raw_store: RawPayloadStore,
        normaliser: Normaliser,
        store: Store,
        base_url: str = "https://www1.hkexnews.hk/search/titlesearch.xhtml",
    ) -> None:
        self._client = client
        self._raw_store = raw_store
        self._normaliser = normaliser
        self._store = store
        self._base_url = base_url

    def collect(self, stock_codes: list[str], job_id: str) -> list[FilingRecord]:
        """Poll HKEX for new filings for each stock_code. Returns newly inserted filings."""
        results: list[FilingRecord] = []

        for stock_code in stock_codes:
            try:
                raw = self._client.fetch(self._base_url, params={"stockCode": stock_code})
            except CollectorAuthError:
                raise
            except CollectorFetchError as exc:
                logger.warning("Fetch error stock_code=%s: %s", stock_code, exc)
                continue

            ref = self._raw_store.put("filings", f"{job_id}_{stock_code}", json.dumps(raw))

            for filing_dict in raw.get("filings", []):
                record = self._normaliser.normalise_filing(filing_dict, raw_payload_ref=ref)
                if record is None:
                    continue

                inserted = self._store.write_filing([record])
                if inserted == 0:
                    logger.info(
                        "DEDUP filing source_url=%s publication_ts=%s",
                        record.source_url,
                        record.publication_ts,
                    )
                else:
                    results.append(record)

        return results

    def sweep(self, stock_codes: list[str], lookback_days: int = 7) -> list[FilingRecord]:
        """Daily sweep: collect filings from the past lookback_days days."""
        job_id = f"sweep_{date.today().isoformat()}"
        results: list[FilingRecord] = []

        for stock_code in stock_codes:
            try:
                raw = self._client.fetch(
                    self._base_url,
                    params={"stockCode": stock_code, "lookbackDays": lookback_days},
                )
            except CollectorAuthError:
                raise
            except CollectorFetchError as exc:
                logger.warning("Fetch error stock_code=%s: %s", stock_code, exc)
                continue

            ref = self._raw_store.put("filings", f"{job_id}_{stock_code}", json.dumps(raw))

            for filing_dict in raw.get("filings", []):
                record = self._normaliser.normalise_filing(filing_dict, raw_payload_ref=ref)
                if record is None:
                    continue

                inserted = self._store.write_filing([record])
                if inserted == 0:
                    logger.info(
                        "DEDUP filing source_url=%s publication_ts=%s",
                        record.source_url,
                        record.publication_ts,
                    )
                else:
                    results.append(record)

        return results
