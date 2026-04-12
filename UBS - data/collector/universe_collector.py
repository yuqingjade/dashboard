"""UniverseCollector: daily OHLCV for universe constituents with membership tracking."""

from __future__ import annotations

import json
import logging
from datetime import date

from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from collector.client import CollectorClient
from models import OHLCVRecord
from normaliser.normaliser import Normaliser
from store.db_models import UniverseMembershipRow
from store.raw_payload_store import RawPayloadStore
from store.store import Store

logger = logging.getLogger("collector")


class UniverseCollector:
    def __init__(
        self,
        client: CollectorClient,
        raw_store: RawPayloadStore,
        normaliser: Normaliser,
        store: Store,
        engine: Engine,
        base_url: str = "https://api.market.example.com",
    ) -> None:
        self._client = client
        self._raw_store = raw_store
        self._normaliser = normaliser
        self._store = store
        self._engine = engine
        self._base_url = base_url

    def collect_daily(self, universe_id: str, job_id: str) -> list[OHLCVRecord]:
        """Fetch daily OHLCV for all active constituents of the given universe."""
        raw = self._client.fetch(
            f"{self._base_url}/universe/{universe_id}/daily",
            params={"job_id": job_id},
        )

        records: list[OHLCVRecord] = []
        for entry in raw.get("tickers", []):
            ticker = entry["ticker"]
            exchange = entry["exchange"]
            ohlcv_dict = entry["ohlcv"]

            self._raw_store.put("universe_ohlcv", f"{job_id}_{universe_id}_{ticker}", json.dumps(entry))

            record = self._normaliser.normalise_ohlcv(ohlcv_dict, exchange=exchange, source_job=job_id)
            if record is not None:
                self._store.write_ohlcv([record])
                records.append(record)

        return records

    def update_membership(
        self,
        universe_id: str,
        current_tickers: list[str],
        effective_date: date,
    ) -> None:
        """Reconcile universe membership: add new tickers, close removed tickers."""
        current_set = set(current_tickers)

        with Session(self._engine) as session:
            stmt = select(UniverseMembershipRow).where(
                UniverseMembershipRow.universe_id == universe_id,
                UniverseMembershipRow.effective_to == None,  # noqa: E711
            )
            existing_rows = session.execute(stmt).scalars().all()
            existing_set = {row.ticker for row in existing_rows}

            # Add new tickers
            for ticker in current_set - existing_set:
                session.add(
                    UniverseMembershipRow(
                        universe_id=universe_id,
                        ticker=ticker,
                        effective_from=effective_date,
                        effective_to=None,
                    )
                )

            # Close removed tickers
            for row in existing_rows:
                if row.ticker not in current_set:
                    row.effective_to = effective_date

            session.commit()
