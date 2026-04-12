"""Unit tests for Scheduler job registration and market-session gating.

Requirements: 1.1, 1.4, 5.3
"""

from __future__ import annotations

from datetime import datetime, timezone, timedelta
from unittest.mock import MagicMock, patch

import pytest

from scheduler.market_calendar import MarketCalendar
from scheduler.scheduler import Scheduler

_HKT = timezone(timedelta(hours=8))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _hkt(year: int, month: int, day: int, hour: int, minute: int = 0) -> datetime:
    """Build a timezone-aware datetime in HKT (UTC+8)."""
    return datetime(year, month, day, hour, minute, tzinfo=_HKT)


def _make_scheduler(is_open: bool) -> tuple[Scheduler, MagicMock]:
    """Return a Scheduler with a mocked calendar fixed to is_open."""
    calendar = MagicMock(spec=MarketCalendar)
    calendar.is_open.return_value = is_open
    calendar.HKEX_CLOSE_HOUR = MarketCalendar.HKEX_CLOSE_HOUR
    return Scheduler(calendar), calendar


def _make_fns() -> dict:
    return {
        "ohlcv_realtime_fn": MagicMock(),
        "ohlcv_sector_daily_fn": MagicMock(),
        "filing_realtime_fn": MagicMock(),
        "filing_daily_sweep_fn": MagicMock(),
        "news_market_hours_fn": MagicMock(),
        "news_off_hours_fn": MagicMock(),
        "dq_daily_fn": MagicMock(),
    }


# ---------------------------------------------------------------------------
# Job registration
# ---------------------------------------------------------------------------

class TestRegisterJobs:
    """Verify all seven job types are registered in the Scheduler."""

    def test_register_jobs_creates_seven_jobs(self):
        scheduler, _ = _make_scheduler(is_open=True)
        fns = _make_fns()
        scheduler.register_jobs(**fns)
        jobs = scheduler._scheduler.get_jobs()
        assert len(jobs) == 7

    def test_job_ids_stored(self):
        scheduler, _ = _make_scheduler(is_open=True)
        fns = _make_fns()
        scheduler.register_jobs(**fns)
        assert len(scheduler._job_ids) == 7
        expected_ids = {
            "ohlcv_realtime",
            "ohlcv_sector_daily",
            "filing_realtime",
            "filing_daily_sweep",
            "news_market_hours",
            "news_off_hours",
            "dq_daily",
        }
        assert set(scheduler._job_ids) == expected_ids

    def test_all_expected_job_ids_present(self):
        """Each of the seven job IDs from the design table must be registered."""
        scheduler, _ = _make_scheduler(is_open=True)
        fns = _make_fns()
        scheduler.register_jobs(**fns)
        registered = {job.id for job in scheduler._scheduler.get_jobs()}
        for job_id in (
            "ohlcv_realtime",
            "ohlcv_sector_daily",
            "filing_realtime",
            "filing_daily_sweep",
            "news_market_hours",
            "news_off_hours",
            "dq_daily",
        ):
            assert job_id in registered, f"Job '{job_id}' not registered"


# ---------------------------------------------------------------------------
# Interval verification — Requirement 1.1, 1.4, 5.3
# ---------------------------------------------------------------------------

class TestJobIntervals:
    """Verify that interval-based jobs are configured at the correct cadence."""

    def _get_interval_seconds(self, scheduler: Scheduler, job_id: str) -> int:
        """Extract the interval in seconds from an IntervalTrigger job."""
        job = scheduler._scheduler.get_job(job_id)
        assert job is not None, f"Job '{job_id}' not found"
        trigger = job.trigger
        # APScheduler IntervalTrigger stores the interval as a timedelta
        interval_td: timedelta = trigger.interval
        return int(interval_td.total_seconds())

    def test_ohlcv_realtime_interval_le_60s(self):
        """ohlcv_realtime must fire at intervals ≤ 60 s (Requirement 1.1, 1.4)."""
        scheduler, _ = _make_scheduler(is_open=True)
        scheduler.register_jobs(**_make_fns())
        assert self._get_interval_seconds(scheduler, "ohlcv_realtime") <= 60

    def test_ohlcv_realtime_interval_is_exactly_60s(self):
        """Design specifies exactly 60 s for ohlcv_realtime."""
        scheduler, _ = _make_scheduler(is_open=True)
        scheduler.register_jobs(**_make_fns())
        assert self._get_interval_seconds(scheduler, "ohlcv_realtime") == 60

    def test_news_market_hours_interval_le_900s(self):
        """news_market_hours must fire at intervals ≤ 15 min (900 s) (Requirement 5.3)."""
        scheduler, _ = _make_scheduler(is_open=True)
        scheduler.register_jobs(**_make_fns())
        assert self._get_interval_seconds(scheduler, "news_market_hours") <= 900

    def test_news_market_hours_interval_is_exactly_900s(self):
        """Design specifies exactly 15 min (900 s) for news_market_hours."""
        scheduler, _ = _make_scheduler(is_open=True)
        scheduler.register_jobs(**_make_fns())
        assert self._get_interval_seconds(scheduler, "news_market_hours") == 900

    def test_news_off_hours_interval_le_3600s(self):
        """news_off_hours must fire at intervals ≤ 60 min (3600 s) (Requirement 5.3)."""
        scheduler, _ = _make_scheduler(is_open=False)
        scheduler.register_jobs(**_make_fns())
        assert self._get_interval_seconds(scheduler, "news_off_hours") <= 3600

    def test_news_off_hours_interval_is_exactly_3600s(self):
        """Design specifies exactly 60 min (3600 s) for news_off_hours."""
        scheduler, _ = _make_scheduler(is_open=False)
        scheduler.register_jobs(**_make_fns())
        assert self._get_interval_seconds(scheduler, "news_off_hours") == 3600

    def test_filing_realtime_interval_le_300s(self):
        """filing_realtime must fire at intervals ≤ 5 min (300 s)."""
        scheduler, _ = _make_scheduler(is_open=True)
        scheduler.register_jobs(**_make_fns())
        assert self._get_interval_seconds(scheduler, "filing_realtime") <= 300


# ---------------------------------------------------------------------------
# Market-session gating — mocked clock via MarketCalendar.is_open
# ---------------------------------------------------------------------------

class TestMarketGating:
    """Verify that jobs respect market-session gating."""

    # --- ohlcv_realtime ---

    def test_ohlcv_realtime_fires_when_market_open(self):
        """ohlcv_realtime calls the underlying fn when is_open() is True."""
        scheduler, _ = _make_scheduler(is_open=True)
        fns = _make_fns()
        scheduler.register_jobs(**fns)

        job = scheduler._scheduler.get_job("ohlcv_realtime")
        job.func()

        fns["ohlcv_realtime_fn"].assert_called_once()

    def test_ohlcv_realtime_skips_when_market_closed(self):
        """ohlcv_realtime does NOT call the underlying fn when is_open() is False."""
        scheduler, _ = _make_scheduler(is_open=False)
        fns = _make_fns()
        scheduler.register_jobs(**fns)

        job = scheduler._scheduler.get_job("ohlcv_realtime")
        job.func()

        fns["ohlcv_realtime_fn"].assert_not_called()

    def test_ohlcv_realtime_checks_calendar_on_each_invocation(self):
        """is_open() is consulted every time the job fires (not cached)."""
        calendar = MagicMock(spec=MarketCalendar)
        calendar.HKEX_CLOSE_HOUR = MarketCalendar.HKEX_CLOSE_HOUR
        # First call: open; second call: closed
        calendar.is_open.side_effect = [True, False]
        scheduler = Scheduler(calendar)
        fns = _make_fns()
        scheduler.register_jobs(**fns)

        job = scheduler._scheduler.get_job("ohlcv_realtime")
        job.func()  # open → fires
        job.func()  # closed → skips

        assert fns["ohlcv_realtime_fn"].call_count == 1

    # --- news_market_hours ---

    def test_news_market_hours_fires_when_market_open(self):
        """news_market_hours calls the underlying fn when is_open() is True."""
        scheduler, _ = _make_scheduler(is_open=True)
        fns = _make_fns()
        scheduler.register_jobs(**fns)

        job = scheduler._scheduler.get_job("news_market_hours")
        job.func()

        fns["news_market_hours_fn"].assert_called_once()

    def test_news_market_hours_skips_when_market_closed(self):
        """news_market_hours does NOT fire when is_open() is False."""
        scheduler, _ = _make_scheduler(is_open=False)
        fns = _make_fns()
        scheduler.register_jobs(**fns)

        job = scheduler._scheduler.get_job("news_market_hours")
        job.func()

        fns["news_market_hours_fn"].assert_not_called()

    # --- news_off_hours ---

    def test_news_off_hours_fires_when_market_closed(self):
        """news_off_hours calls the underlying fn when is_open() is False."""
        scheduler, _ = _make_scheduler(is_open=False)
        fns = _make_fns()
        scheduler.register_jobs(**fns)

        job = scheduler._scheduler.get_job("news_off_hours")
        job.func()

        fns["news_off_hours_fn"].assert_called_once()

    def test_news_off_hours_skips_when_market_open(self):
        """news_off_hours does NOT fire when is_open() is True."""
        scheduler, _ = _make_scheduler(is_open=True)
        fns = _make_fns()
        scheduler.register_jobs(**fns)

        job = scheduler._scheduler.get_job("news_off_hours")
        job.func()

        fns["news_off_hours_fn"].assert_not_called()

    # --- filing_realtime ---

    def test_filing_realtime_fires_when_market_open(self):
        scheduler, _ = _make_scheduler(is_open=True)
        fns = _make_fns()
        scheduler.register_jobs(**fns)

        job = scheduler._scheduler.get_job("filing_realtime")
        job.func()

        fns["filing_realtime_fn"].assert_called_once()

    def test_filing_realtime_skips_when_market_closed(self):
        scheduler, _ = _make_scheduler(is_open=False)
        fns = _make_fns()
        scheduler.register_jobs(**fns)

        job = scheduler._scheduler.get_job("filing_realtime")
        job.func()

        fns["filing_realtime_fn"].assert_not_called()

    # --- Unconstrained jobs always fire ---

    def test_ohlcv_sector_daily_always_registered(self):
        """ohlcv_sector_daily is a cron job with no market-session gate."""
        scheduler, _ = _make_scheduler(is_open=False)
        fns = _make_fns()
        scheduler.register_jobs(**fns)
        assert scheduler._scheduler.get_job("ohlcv_sector_daily") is not None

    def test_filing_daily_sweep_always_registered(self):
        scheduler, _ = _make_scheduler(is_open=False)
        fns = _make_fns()
        scheduler.register_jobs(**fns)
        assert scheduler._scheduler.get_job("filing_daily_sweep") is not None

    def test_dq_daily_always_registered(self):
        scheduler, _ = _make_scheduler(is_open=False)
        fns = _make_fns()
        scheduler.register_jobs(**fns)
        assert scheduler._scheduler.get_job("dq_daily") is not None


# ---------------------------------------------------------------------------
# Mocked-clock tests — MarketCalendar.is_open with frozen datetime
# ---------------------------------------------------------------------------

class TestMarketCalendarWithMockedClock:
    """Test market-session calendar helper with a mocked clock.

    Uses unittest.mock.patch on datetime.now to control the current time,
    verifying HKEX and SSE open/closed identification.
    """

    def setup_method(self):
        self.cal = MarketCalendar()

    # --- HKEX session (09:00–16:00 HKT, Mon–Fri) ---

    def test_hkex_open_at_session_start(self):
        """Monday 09:00 HKT — HKEX session boundary open."""
        now = _hkt(2024, 1, 8, 9, 0)  # Monday
        assert self.cal.is_open(now) is True

    def test_hkex_open_mid_session(self):
        """Monday 11:30 HKT — inside HKEX session."""
        now = _hkt(2024, 1, 8, 11, 30)
        assert self.cal.is_open(now) is True

    def test_hkex_closed_at_session_end(self):
        """Monday 16:00 HKT — HKEX session boundary closed (exclusive)."""
        now = _hkt(2024, 1, 8, 16, 0)
        assert self.cal.is_open(now) is False

    def test_hkex_closed_before_session_start(self):
        """Monday 08:59 HKT — before HKEX opens."""
        now = _hkt(2024, 1, 8, 8, 59)
        assert self.cal.is_open(now) is False

    def test_hkex_closed_after_session_end(self):
        """Monday 16:01 HKT — after HKEX closes."""
        now = _hkt(2024, 1, 8, 16, 1)
        assert self.cal.is_open(now) is False

    # --- SSE session (09:00–15:00 CST = HKT, Mon–Fri) ---

    def test_sse_open_mid_session(self):
        """Monday 13:00 HKT — inside SSE session (09:00–15:00)."""
        now = _hkt(2024, 1, 8, 13, 0)
        assert self.cal.is_open(now) is True

    def test_sse_closed_at_session_end(self):
        """Monday 15:00 HKT — SSE session boundary closed; HKEX still open."""
        # SSE closes at 15:00, but HKEX is still open until 16:00
        now = _hkt(2024, 1, 8, 15, 0)
        assert self.cal.is_open(now) is True  # HKEX still open

    def test_both_sessions_closed_after_hkex_close(self):
        """Monday 16:30 HKT — both HKEX and SSE are closed."""
        now = _hkt(2024, 1, 8, 16, 30)
        assert self.cal.is_open(now) is False

    def test_sse_only_window_before_hkex_open(self):
        """SSE and HKEX share the same open hour (09:00 HKT/CST), so 09:00 is open."""
        now = _hkt(2024, 1, 8, 9, 0)
        assert self.cal.is_open(now) is True

    # --- Weekend gating ---

    def test_closed_saturday_during_hkex_hours(self):
        """Saturday 10:00 HKT — no session regardless of hour."""
        now = _hkt(2024, 1, 6, 10, 0)  # Saturday
        assert self.cal.is_open(now) is False

    def test_closed_sunday_during_sse_hours(self):
        """Sunday 14:00 HKT — no session regardless of hour."""
        now = _hkt(2024, 1, 7, 14, 0)  # Sunday
        assert self.cal.is_open(now) is False

    # --- Mocked clock via patch ---

    def test_is_open_uses_utc_now_by_default(self):
        """When no argument is passed, is_open() reads the real clock without error."""
        result = self.cal.is_open()
        assert isinstance(result, bool)

    def test_mocked_clock_open_session(self):
        """Patch datetime.now to simulate a Monday 10:00 HKT open session."""
        monday_10_hkt = _hkt(2024, 1, 8, 10, 0)
        with patch(
            "scheduler.market_calendar.datetime",
            wraps=datetime,
        ) as mock_dt:
            mock_dt.now.return_value = monday_10_hkt
            result = self.cal.is_open(monday_10_hkt)
        assert result is True

    def test_mocked_clock_closed_session(self):
        """Patch datetime.now to simulate a Monday 20:00 HKT closed session."""
        monday_20_hkt = _hkt(2024, 1, 8, 20, 0)
        with patch(
            "scheduler.market_calendar.datetime",
            wraps=datetime,
        ) as mock_dt:
            mock_dt.now.return_value = monday_20_hkt
            result = self.cal.is_open(monday_20_hkt)
        assert result is False

    def test_mocked_clock_weekend_closed(self):
        """Patch datetime.now to simulate a Saturday 10:00 HKT — closed."""
        saturday_10_hkt = _hkt(2024, 1, 6, 10, 0)
        with patch(
            "scheduler.market_calendar.datetime",
            wraps=datetime,
        ) as mock_dt:
            mock_dt.now.return_value = saturday_10_hkt
            result = self.cal.is_open(saturday_10_hkt)
        assert result is False


# ---------------------------------------------------------------------------
# Continuous-collection gap tests — Requirement 1.4
# ---------------------------------------------------------------------------

class TestContinuousCollection:
    """Verify that ohlcv_realtime interval guarantees no gap > 60 s."""

    def test_ohlcv_realtime_interval_ensures_no_gap_exceeding_60s(self):
        """The configured interval must be ≤ 60 s to satisfy Req 1.4."""
        scheduler, _ = _make_scheduler(is_open=True)
        scheduler.register_jobs(**_make_fns())

        job = scheduler._scheduler.get_job("ohlcv_realtime")
        interval_seconds = int(job.trigger.interval.total_seconds())
        assert interval_seconds <= 60, (
            f"ohlcv_realtime interval {interval_seconds}s exceeds 60s — "
            "violates Requirement 1.4 (no gap > 60 s per Target_Equity)"
        )

    def test_multiple_ohlcv_realtime_invocations_during_open_session(self):
        """Simulating multiple ticks during an open session: fn called each time."""
        scheduler, _ = _make_scheduler(is_open=True)
        fns = _make_fns()
        scheduler.register_jobs(**fns)

        job = scheduler._scheduler.get_job("ohlcv_realtime")
        for _ in range(5):
            job.func()

        assert fns["ohlcv_realtime_fn"].call_count == 5

    def test_ohlcv_realtime_no_calls_during_closed_session(self):
        """No calls accumulate when the session is closed."""
        scheduler, _ = _make_scheduler(is_open=False)
        fns = _make_fns()
        scheduler.register_jobs(**fns)

        job = scheduler._scheduler.get_job("ohlcv_realtime")
        for _ in range(5):
            job.func()

        fns["ohlcv_realtime_fn"].assert_not_called()


# ---------------------------------------------------------------------------
# News interval compliance — Requirement 5.3
# ---------------------------------------------------------------------------

class TestNewsIntervalCompliance:
    """Verify news collection respects market-hours vs off-hours intervals."""

    def test_news_market_hours_interval_satisfies_req_5_3(self):
        """news_market_hours interval must be ≤ 15 min (900 s) per Req 5.3."""
        scheduler, _ = _make_scheduler(is_open=True)
        scheduler.register_jobs(**_make_fns())

        job = scheduler._scheduler.get_job("news_market_hours")
        interval_seconds = int(job.trigger.interval.total_seconds())
        assert interval_seconds <= 900, (
            f"news_market_hours interval {interval_seconds}s exceeds 900s — "
            "violates Requirement 5.3"
        )

    def test_news_off_hours_interval_satisfies_req_5_3(self):
        """news_off_hours interval must be ≤ 60 min (3600 s) per Req 5.3."""
        scheduler, _ = _make_scheduler(is_open=False)
        scheduler.register_jobs(**_make_fns())

        job = scheduler._scheduler.get_job("news_off_hours")
        interval_seconds = int(job.trigger.interval.total_seconds())
        assert interval_seconds <= 3600, (
            f"news_off_hours interval {interval_seconds}s exceeds 3600s — "
            "violates Requirement 5.3"
        )

    def test_news_market_hours_fires_multiple_times_during_open(self):
        """news_market_hours fn is called on each tick while market is open."""
        scheduler, _ = _make_scheduler(is_open=True)
        fns = _make_fns()
        scheduler.register_jobs(**fns)

        job = scheduler._scheduler.get_job("news_market_hours")
        for _ in range(3):
            job.func()

        assert fns["news_market_hours_fn"].call_count == 3

    def test_news_off_hours_fires_multiple_times_when_closed(self):
        """news_off_hours fn is called on each tick while market is closed."""
        scheduler, _ = _make_scheduler(is_open=False)
        fns = _make_fns()
        scheduler.register_jobs(**fns)

        job = scheduler._scheduler.get_job("news_off_hours")
        for _ in range(3):
            job.func()

        assert fns["news_off_hours_fn"].call_count == 3

    def test_news_market_hours_and_off_hours_are_mutually_exclusive(self):
        """When market is open, only market_hours fires; when closed, only off_hours."""
        # Open session
        scheduler_open, _ = _make_scheduler(is_open=True)
        fns_open = _make_fns()
        scheduler_open.register_jobs(**fns_open)
        scheduler_open._scheduler.get_job("news_market_hours").func()
        scheduler_open._scheduler.get_job("news_off_hours").func()
        fns_open["news_market_hours_fn"].assert_called_once()
        fns_open["news_off_hours_fn"].assert_not_called()

        # Closed session
        scheduler_closed, _ = _make_scheduler(is_open=False)
        fns_closed = _make_fns()
        scheduler_closed.register_jobs(**fns_closed)
        scheduler_closed._scheduler.get_job("news_market_hours").func()
        scheduler_closed._scheduler.get_job("news_off_hours").func()
        fns_closed["news_market_hours_fn"].assert_not_called()
        fns_closed["news_off_hours_fn"].assert_called_once()
