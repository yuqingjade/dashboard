"""Data Quality Monitor for the market-data-intelligence system."""

from __future__ import annotations

import logging
from datetime import date
from decimal import Decimal
from typing import Callable

from sqlalchemy import Engine, func, insert, select
from sqlalchemy.orm import Session

from models import CompletenessMetric, OHLCVRecord, PriceAnomaly
from store.db_models import CompletenessMetricRow, PriceAnomalyRow

logger = logging.getLogger(__name__)


def _default_alert(payload: dict) -> None:
    logger.error("DQ alert: %s", payload)


class DQMonitor:
    def __init__(
        self,
        engine: Engine,
        alert_fn: Callable[[dict], None] | None = None,
    ) -> None:
        self._engine = engine
        self._alert_fn = alert_fn if alert_fn is not None else _default_alert

    def compute_completeness(
        self,
        source: str,
        instrument: str,
        date: date,
        expected: int,
        received: int,
    ) -> CompletenessMetric:
        if expected == 0:
            logger.warning(
                "compute_completeness called with expected=0 for %s/%s on %s",
                source, instrument, date,
            )
            ratio = 0.0
        else:
            ratio = received / expected

        with Session(self._engine) as session:
            stmt = insert(CompletenessMetricRow).prefix_with("OR REPLACE").values(
                instrument=instrument,
                source=source,
                date=date,
                expected=expected,
                received=received,
                ratio=ratio,
            )
            session.execute(stmt)
            session.commit()

        if ratio < 0.95:
            self._alert_fn({
                "instrument": instrument,
                "source": source,
                "date": date,
                "ratio": ratio,
            })

        return CompletenessMetric(
            instrument=instrument,
            source=source,
            date=str(date),
            expected=expected,
            received=received,
            ratio=ratio,
        )

    def detect_anomalies(
        self,
        ticker: str,
        exchange: str,
        records: list[OHLCVRecord],
    ) -> list[PriceAnomaly]:
        if len(records) < 2:
            return []

        sorted_records = sorted(records, key=lambda r: r.timestamp)
        anomalies: list[PriceAnomaly] = []

        with Session(self._engine) as session:
            for prior, current in zip(sorted_records, sorted_records[1:]):
                if prior.close == 0:
                    continue
                pct_change = abs(current.close - prior.close) / prior.close
                if pct_change > Decimal("0.20"):
                    anomaly = PriceAnomaly(
                        instrument=ticker,
                        timestamp=current.timestamp,
                        prior_close=prior.close,
                        current_close=current.close,
                        pct_change=float(pct_change),
                        flagged=True,
                        confirmed_by_operator=False,
                    )
                    session.execute(
                        insert(PriceAnomalyRow).values(
                            instrument=ticker,
                            timestamp=current.timestamp,
                            prior_close=prior.close,
                            current_close=current.close,
                            pct_change=float(pct_change),
                            flagged=True,
                            confirmed_by_operator=False,
                        )
                    )
                    anomalies.append(anomaly)
            session.commit()

        return anomalies

    def get_health(self) -> dict:
        # For each (source, instrument), get the row with the most recent date
        subq = (
            select(
                CompletenessMetricRow.source,
                CompletenessMetricRow.instrument,
                func.max(CompletenessMetricRow.date).label("max_date"),
            )
            .group_by(CompletenessMetricRow.source, CompletenessMetricRow.instrument)
            .subquery()
        )

        stmt = select(CompletenessMetricRow).join(
            subq,
            (CompletenessMetricRow.source == subq.c.source)
            & (CompletenessMetricRow.instrument == subq.c.instrument)
            & (CompletenessMetricRow.date == subq.c.max_date),
        )

        with Session(self._engine) as session:
            rows = session.execute(stmt).scalars().all()

        status = "ok"
        sources: dict = {}

        for row in rows:
            if row.ratio < 0.95:
                status = "degraded"
            sources.setdefault(row.source, {})[row.instrument] = {
                "last_success_ts": int(row.date.strftime("%s")) if hasattr(row.date, "strftime") else int(row.date),
            }

        return {"status": status, "sources": sources}
