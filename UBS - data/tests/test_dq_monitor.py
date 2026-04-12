"""Tests for DQMonitor."""

from __future__ import annotations

import datetime
from decimal import Decimal

import pytest
from sqlalchemy import create_engine

from models import OHLCVRecord
from store.database import Base
from store.db_models import CompletenessMetricRow, PriceAnomalyRow  # noqa: F401 – ensure tables registered
from dq_monitor.monitor import DQMonitor


@pytest.fixture()
def engine():
    eng = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(eng)
    yield eng
    eng.dispose()


@pytest.fixture()
def monitor(engine):
    return DQMonitor(engine)


TODAY = datetime.date(2024, 1, 15)


def _ohlcv(ticker: str, ts: int, close: Decimal, exchange: str = "NYSE") -> OHLCVRecord:
    return OHLCVRecord(
        exchange=exchange,
        ticker=ticker,
        timestamp=ts,
        open=close,
        high=close,
        low=close,
        close=close,
        volume=1000,
        bar_type="1d",
    )


# ---------------------------------------------------------------------------
# compute_completeness
# ---------------------------------------------------------------------------

def test_compute_completeness_writes_metric(engine, monitor):
    metric = monitor.compute_completeness("src", "AAPL", TODAY, 100, 95)
    assert metric.ratio == pytest.approx(0.95)
    assert metric.instrument == "AAPL"
    assert metric.source == "src"
    assert metric.expected == 100
    assert metric.received == 95


def test_compute_completeness_triggers_alert_below_threshold(engine):
    alerts = []
    m = DQMonitor(engine, alert_fn=alerts.append)
    m.compute_completeness("src", "AAPL", TODAY, 100, 80)
    assert len(alerts) == 1
    assert alerts[0]["instrument"] == "AAPL"
    assert alerts[0]["ratio"] == pytest.approx(0.80)


def test_compute_completeness_no_alert_above_threshold(engine):
    alerts = []
    m = DQMonitor(engine, alert_fn=alerts.append)
    m.compute_completeness("src", "AAPL", TODAY, 100, 96)
    assert alerts == []


# ---------------------------------------------------------------------------
# detect_anomalies
# ---------------------------------------------------------------------------

def test_detect_anomalies_flags_large_change(monitor):
    records = [
        _ohlcv("AAPL", 1000, Decimal("100.00")),
        _ohlcv("AAPL", 2000, Decimal("130.00")),  # 30% jump
    ]
    anomalies = monitor.detect_anomalies("AAPL", "NYSE", records)
    assert len(anomalies) == 1
    assert anomalies[0].pct_change == pytest.approx(0.30)
    assert anomalies[0].flagged is True
    assert anomalies[0].confirmed_by_operator is False


def test_detect_anomalies_skips_small_change(monitor):
    records = [
        _ohlcv("AAPL", 1000, Decimal("100.00")),
        _ohlcv("AAPL", 2000, Decimal("110.00")),  # 10% – below threshold
    ]
    anomalies = monitor.detect_anomalies("AAPL", "NYSE", records)
    assert anomalies == []


def test_detect_anomalies_requires_two_records(monitor):
    records = [_ohlcv("AAPL", 1000, Decimal("100.00"))]
    assert monitor.detect_anomalies("AAPL", "NYSE", records) == []
    assert monitor.detect_anomalies("AAPL", "NYSE", []) == []


# ---------------------------------------------------------------------------
# get_health
# ---------------------------------------------------------------------------

def test_get_health_returns_ok_when_all_complete(engine, monitor):
    monitor.compute_completeness("src", "AAPL", TODAY, 100, 100)
    monitor.compute_completeness("src", "MSFT", TODAY, 100, 98)
    health = monitor.get_health()
    assert health["status"] == "ok"
    assert "AAPL" in health["sources"]["src"]
    assert "MSFT" in health["sources"]["src"]


def test_get_health_returns_degraded_when_low_ratio(engine, monitor):
    monitor.compute_completeness("src", "AAPL", TODAY, 100, 100)
    monitor.compute_completeness("src", "MSFT", TODAY, 100, 80)  # below 0.95
    health = monitor.get_health()
    assert health["status"] == "degraded"
