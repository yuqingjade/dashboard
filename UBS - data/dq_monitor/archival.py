"""Archival job for moving old OHLCV records to cold storage."""

from __future__ import annotations

import json
import os
from datetime import date, timedelta

from sqlalchemy import Engine, delete, select
from sqlalchemy.orm import Session

from store.db_models import OHLCVRow


class ArchivalJob:
    def __init__(self, engine: Engine, archive_dir: str = "./archive") -> None:
        self._engine = engine
        self._archive_dir = archive_dir

    def run(self, retention_days: int = 365) -> dict:
        """Move OHLCV records older than retention_days to cold storage.

        Records are written to {archive_dir}/ohlcv_archive.jsonl (append mode)
        and removed from the DB.

        Returns: {"archived": int}
        """
        cutoff_date = date.today() - timedelta(days=retention_days)
        cutoff_ts = int(cutoff_date.strftime("%s")) * 1000  # Unix ms

        os.makedirs(self._archive_dir, exist_ok=True)
        archive_path = os.path.join(self._archive_dir, "ohlcv_archive.jsonl")

        with Session(self._engine) as session:
            rows = session.execute(
                select(OHLCVRow).where(OHLCVRow.ts < cutoff_ts)
            ).scalars().all()

            if not rows:
                return {"archived": 0}

            with open(archive_path, "a") as f:
                for row in rows:
                    record = {
                        "exchange": row.exchange,
                        "ticker": row.ticker,
                        "ts": row.ts,
                        "bar_type": row.bar_type,
                        "open": str(row.open),
                        "high": str(row.high),
                        "low": str(row.low),
                        "close": str(row.close),
                        "volume": row.volume,
                    }
                    f.write(json.dumps(record) + "\n")

            session.execute(
                delete(OHLCVRow).where(OHLCVRow.ts < cutoff_ts)
            )
            session.commit()

        return {"archived": len(rows)}
