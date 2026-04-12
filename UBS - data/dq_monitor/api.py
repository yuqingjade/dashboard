"""FastAPI application for the DQ Monitor."""

from __future__ import annotations

from fastapi import FastAPI

from dq_monitor.monitor import DQMonitor


def create_app(monitor: DQMonitor) -> FastAPI:
    app = FastAPI()

    @app.get("/health")
    def health() -> dict:
        return monitor.get_health()

    return app
