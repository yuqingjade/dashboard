"""BackfillCollector: iterates a date range and backfills OHLCV data."""

from __future__ import annotations

import json
import logging
import time
import uuid
from datetime import date, timedelta
from typing import Optional

from sqlalchemy import Engine
from sqlalchemy.orm import Session

from collector.client import CollectorAuthError, CollectorClient, CollectorFetchError
from models import CollectorResult, OHLCVRecord
from normaliser.normaliser import Normaliser
from store.db_models import BackfillJobRow
from store.raw_payload_store import RawPayloadStore
from store.store import Store

logger = logging.getLogger("collector")


class BackfillCollector:
    def __init__(
        self,
        client: CollectorClient,
        raw_store: RawPayloadStore,
        normaliser: Normaliser,
        store: Store,
        source: str,
        exchange: str,
        base_url: str,
        engine: Engine,
    ) -> None:
        self._client = client
        self._raw_store = raw_store
        self._normaliser = normaliser
        self._store = store
        self._source = source
        self._exchange = exchange
        self._base_url = base_url
        self._engine = engine

    def run(
        self,
        ticker: str,
        from_date: date,
        to_date: date,
        bar_type: str = "1d",
    ) -> CollectorResult:
        job_uuid = uuid.uuid4()
        job_id = str(job_uuid)
        started_at = int(time.time() * 1000)

        with Session(self._engine) as session:
            job_row = BackfillJobRow(
                job_id=job_uuid,
                ticker=ticker,
                source=self._source,
                started_at=started_at,
                completed_at=None,
                records_written=None,
                status="running",
            )
            session.add(job_row)
            session.commit()

        records_written = 0
        records_failed = 0
        gaps = 0
        errors = []

        current = from_date
        while current <= to_date:
            try:
                raw = self._client.fetch(
                    f"{self._base_url}/ohlcv/daily",
                    params={"ticker": ticker, "date": current.isoformat()},
                )

                if raw == {} or raw == []:
                    logger.warning(
                        "GAP: no data for ticker=%s date=%s source=%s",
                        ticker, current.isoformat(), self._source,
                    )
                    gaps += 1
                else:
                    key = f"{job_id}_{ticker}_{current.isoformat()}"
                    self._raw_store.put("ohlcv", key, json.dumps(raw))

                    record: Optional[OHLCVRecord] = self._normaliser.normalise_ohlcv(
                        raw, exchange=self._exchange, source_job=job_id
                    )
                    if record is not None:
                        written = self._store.write_ohlcv([record])
                        records_written += written

            except CollectorAuthError:
                raise
            except CollectorFetchError as exc:
                logger.warning(
                    "Fetch error ticker=%s date=%s: %s", ticker, current.isoformat(), exc
                )
                records_failed += 1
                errors.append(exc.error)

            current += timedelta(days=1)

        completed_at = int(time.time() * 1000)

        with Session(self._engine) as session:
            row = session.get(BackfillJobRow, job_uuid)
            if row is not None:
                row.status = "completed"
                row.completed_at = completed_at
                row.records_written = records_written
                session.commit()

        import datetime as _dt
        return CollectorResult(
            job_id=job_id,
            records_fetched=records_written,
            records_failed=records_failed,
            errors=errors,
            completed_at=_dt.datetime.fromtimestamp(completed_at / 1000, tz=_dt.timezone.utc).isoformat(),
        )
