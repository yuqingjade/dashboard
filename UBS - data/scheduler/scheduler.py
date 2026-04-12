"""Scheduler — APScheduler-backed job manager for the pipeline."""

from __future__ import annotations

from typing import Callable

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger

from scheduler.market_calendar import MarketCalendar


class Scheduler:
    def __init__(self, market_calendar: "MarketCalendar") -> None:
        self._calendar = market_calendar
        self._scheduler = BackgroundScheduler()
        self._job_ids: list[str] = []

    # ------------------------------------------------------------------
    # Job registration
    # ------------------------------------------------------------------

    def register_jobs(
        self,
        ohlcv_realtime_fn: Callable,
        ohlcv_sector_daily_fn: Callable,
        filing_realtime_fn: Callable,
        filing_daily_sweep_fn: Callable,
        news_market_hours_fn: Callable,
        news_off_hours_fn: Callable,
        dq_daily_fn: Callable,
    ) -> None:
        """Register all seven scheduled jobs."""
        cal = self._calendar

        # 1. ohlcv_realtime — every 60 s, only when market is open
        def _ohlcv_realtime() -> None:
            if cal.is_open():
                ohlcv_realtime_fn()

        job = self._scheduler.add_job(
            _ohlcv_realtime,
            trigger=IntervalTrigger(seconds=60),
            id="ohlcv_realtime",
        )
        self._job_ids.append(job.id)

        # 2. ohlcv_sector_daily — cron at HKEX close (16:00 HKT)
        job = self._scheduler.add_job(
            ohlcv_sector_daily_fn,
            trigger=CronTrigger(
                hour=MarketCalendar.HKEX_CLOSE_HOUR,
                minute=0,
                timezone="Asia/Hong_Kong",
            ),
            id="ohlcv_sector_daily",
        )
        self._job_ids.append(job.id)

        # 3. filing_realtime — every 300 s, only when market is open
        def _filing_realtime() -> None:
            if cal.is_open():
                filing_realtime_fn()

        job = self._scheduler.add_job(
            _filing_realtime,
            trigger=IntervalTrigger(seconds=300),
            id="filing_realtime",
        )
        self._job_ids.append(job.id)

        # 4. filing_daily_sweep — cron 02:00 UTC
        job = self._scheduler.add_job(
            filing_daily_sweep_fn,
            trigger=CronTrigger(hour=2, minute=0, timezone="UTC"),
            id="filing_daily_sweep",
        )
        self._job_ids.append(job.id)

        # 5. news_market_hours — every 900 s, only when market is open
        def _news_market_hours() -> None:
            if cal.is_open():
                news_market_hours_fn()

        job = self._scheduler.add_job(
            _news_market_hours,
            trigger=IntervalTrigger(seconds=900),
            id="news_market_hours",
        )
        self._job_ids.append(job.id)

        # 6. news_off_hours — every 3600 s, only when market is CLOSED
        def _news_off_hours() -> None:
            if not cal.is_open():
                news_off_hours_fn()

        job = self._scheduler.add_job(
            _news_off_hours,
            trigger=IntervalTrigger(seconds=3600),
            id="news_off_hours",
        )
        self._job_ids.append(job.id)

        # 7. dq_daily — cron 06:00 UTC
        job = self._scheduler.add_job(
            dq_daily_fn,
            trigger=CronTrigger(hour=6, minute=0, timezone="UTC"),
            id="dq_daily",
        )
        self._job_ids.append(job.id)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Start the background scheduler."""
        self._scheduler.start()

    def stop(self) -> None:
        """Shut down the background scheduler."""
        self._scheduler.shutdown()
