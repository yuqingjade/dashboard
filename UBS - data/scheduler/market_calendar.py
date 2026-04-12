"""Market session calendar for HKEX and SSE."""

from __future__ import annotations

from datetime import datetime, timezone, timedelta


_HKT = timezone(timedelta(hours=8))  # UTC+8 (same as CST)


class MarketCalendar:
    HKEX_OPEN_HOUR = 9    # HKT
    HKEX_CLOSE_HOUR = 16  # HKT
    SSE_OPEN_HOUR = 9     # CST
    SSE_CLOSE_HOUR = 15   # CST

    def is_open(self, now: datetime | None = None) -> bool:
        """Return True if HKEX or SSE is currently in a trading session."""
        if now is None:
            now = datetime.now(timezone.utc)

        local = now.astimezone(_HKT)
        weekday = local.weekday()  # 0=Monday … 6=Sunday

        if weekday >= 5:  # Saturday or Sunday
            return False

        hour = local.hour
        minute = local.minute
        time_val = hour * 60 + minute  # minutes since midnight

        hkex_open = self.HKEX_OPEN_HOUR * 60
        hkex_close = self.HKEX_CLOSE_HOUR * 60
        sse_open = self.SSE_OPEN_HOUR * 60
        sse_close = self.SSE_CLOSE_HOUR * 60

        if hkex_open <= time_val < hkex_close:
            return True
        if sse_open <= time_val < sse_close:
            return True

        return False
