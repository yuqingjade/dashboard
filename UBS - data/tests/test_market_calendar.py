"""Unit tests for MarketCalendar.is_open()."""

from __future__ import annotations

from datetime import datetime, timezone, timedelta

import pytest

from scheduler.market_calendar import MarketCalendar

_HKT = timezone(timedelta(hours=8))


def _hkt(year: int, month: int, day: int, hour: int, minute: int = 0) -> datetime:
    """Build a timezone-aware datetime in HKT."""
    return datetime(year, month, day, hour, minute, tzinfo=_HKT)


class TestIsOpen:
    def setup_method(self):
        self.cal = MarketCalendar()

    # --- HKEX hours ---

    def test_is_open_during_hkex_hours(self):
        # Monday 10:00 HKT — inside HKEX session (09:00–16:00)
        now = _hkt(2024, 1, 8, 10, 0)  # 2024-01-08 is a Monday
        assert self.cal.is_open(now) is True

    def test_is_open_at_hkex_open(self):
        # Monday 09:00 HKT — boundary open
        now = _hkt(2024, 1, 8, 9, 0)
        assert self.cal.is_open(now) is True

    def test_is_closed_at_hkex_close(self):
        # Monday 16:00 HKT — boundary closed (exclusive)
        now = _hkt(2024, 1, 8, 16, 0)
        assert self.cal.is_open(now) is False

    def test_is_closed_outside_hours(self):
        # Monday 20:00 HKT — after both sessions
        now = _hkt(2024, 1, 8, 20, 0)
        assert self.cal.is_open(now) is False

    # --- SSE hours (09:00–15:00 CST = same UTC+8 offset) ---

    def test_is_open_during_sse_hours(self):
        # Monday 14:00 HKT/CST — inside SSE session (09:00–15:00)
        now = _hkt(2024, 1, 8, 14, 0)
        assert self.cal.is_open(now) is True

    def test_is_closed_after_sse_close_before_hkex_close(self):
        # Monday 15:30 HKT — SSE closed (>=15:00), HKEX still open (<16:00)
        now = _hkt(2024, 1, 8, 15, 30)
        assert self.cal.is_open(now) is True  # HKEX still open

    def test_is_closed_after_both_sessions(self):
        # Monday 16:30 HKT — both sessions closed
        now = _hkt(2024, 1, 8, 16, 30)
        assert self.cal.is_open(now) is False

    # --- Weekends ---

    def test_is_closed_on_weekend_saturday(self):
        # Saturday 10:00 HKT
        now = _hkt(2024, 1, 6, 10, 0)  # 2024-01-06 is a Saturday
        assert self.cal.is_open(now) is False

    def test_is_closed_on_weekend_sunday(self):
        # Sunday 10:00 HKT
        now = _hkt(2024, 1, 7, 10, 0)  # 2024-01-07 is a Sunday
        assert self.cal.is_open(now) is False

    # --- Default (no argument) ---

    def test_is_open_uses_utc_now_when_none(self):
        # Just verify it doesn't raise; result depends on actual time
        result = self.cal.is_open(None)
        assert isinstance(result, bool)
