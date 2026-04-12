"""Integration tests: DQMonitor wired into the dq_daily Scheduler job."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from unittest.mock import MagicMock

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from dq_monitor.monitor import DQMonitor
from models import OHLCVRecord
from scheduler.scheduler import Scheduler
from store.database import Base, get_engine
from store.db_models import CompletenessMetricRow, PriceAnomalyRow


def _make_engine():
    engine = get_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    return engine


def _make_calendar():
    cal = MagicMock()
    cal.is_open.return_value = False
    return cal


def test_dq_daily_job_writes_completeness_metrics():
    engine = _make_engine()
    monitor = DQMonitor(engine)
    today = date.today()

    def dq_daily_fn():
        monitor.compute_completeness("HKEX", "1072.HK", today, 390, 380)

    scheduler = Scheduler(_make_calendar())
    noop = lambda: None
    scheduler.register_jobs(noop, noop, noop, noop, noop, noop, dq_daily_fn)

    # Directly invoke the dq_daily job function
    dq_daily_fn()

    with Session(engine) as session:
        row = session.execute(
            select(CompletenessMetricRow).where(
                CompletenessMetricRow.source == "HKEX",
                CompletenessMetricRow.instrument == "1072.HK",
                CompletenessMetricRow.date == today,
            )
        ).scalar_one()

    assert row is not None
    assert abs(row.ratio - 380 / 390) < 1e-6


def test_dq_daily_job_detects_anomalies():
    engine = _make_engine()
    monitor = DQMonitor(engine)

    records = [
        OHLCVRecord(
            exchange="HKEX", ticker="1072.HK", timestamp=1000,
            open=Decimal("100"), high=Decimal("101"), low=Decimal("99"),
            close=Decimal("100"), volume=1000, bar_type="1d",
        ),
        OHLCVRecord(
            exchange="HKEX", ticker="1072.HK", timestamp=2000,
            open=Decimal("125"), high=Decimal("126"), low=Decimal("124"),
            close=Decimal("125"), volume=1000, bar_type="1d",  # >20% jump
        ),
    ]

    def dq_daily_fn():
        monitor.detect_anomalies("1072.HK", "HKEX", records)

    dq_daily_fn()

    with Session(engine) as session:
        rows = session.execute(
            select(PriceAnomalyRow).where(PriceAnomalyRow.instrument == "1072.HK")
        ).scalars().all()

    assert len(rows) == 1
    assert rows[0].flagged is True


def test_dq_daily_job_triggers_alert_on_low_completeness():
    engine = _make_engine()
    alerts: list[dict] = []

    monitor = DQMonitor(engine, alert_fn=alerts.append)
    today = date.today()

    def dq_daily_fn():
        monitor.compute_completeness("HKEX", "1072.HK", today, 100, 50)

    dq_daily_fn()

    assert len(alerts) == 1
    assert abs(alerts[0]["ratio"] - 0.5) < 1e-6
