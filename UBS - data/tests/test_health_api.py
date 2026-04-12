"""Tests for the DQ Monitor health API endpoint."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from store.database import Base
from store.db_models import CompletenessMetricRow, PriceAnomalyRow  # noqa: F401
from dq_monitor.monitor import DQMonitor
from dq_monitor.api import create_app


@pytest.fixture()
def client():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    monitor = DQMonitor(engine)
    app = create_app(monitor)
    return TestClient(app)


def test_health_endpoint_returns_200(client):
    response = client.get("/health")
    assert response.status_code == 200


def test_health_endpoint_returns_ok_status(client):
    response = client.get("/health")
    data = response.json()
    assert data["status"] == "ok"
