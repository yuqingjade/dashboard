"""CollectorClient with retry logic for the market-data-intelligence system."""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone

import httpx

from models import CollectorError

logger = logging.getLogger("collector")


class CollectorFetchError(Exception):
    """Raised after all retries are exhausted."""

    def __init__(self, error: CollectorError) -> None:
        self.error = error
        super().__init__(f"All retries exhausted: {error.reason}")


class CollectorAuthError(Exception):
    """Raised immediately on HTTP 401 or 403 — no retry."""

    def __init__(self, error: CollectorError) -> None:
        self.error = error
        super().__init__(f"Auth error ({error.reason})")


class CollectorClient:
    # Delays between retry attempts (after each failure except the last).
    # Attempt 1 → fail → sleep 1s → attempt 2 → fail → sleep 2s → attempt 3 → fail → sleep 4s → attempt 4 → fail → raise
    # Total: 1 initial attempt + 3 retries = 4 attempts; delays: 1s, 2s, 4s
    _RETRY_DELAYS = [1, 2, 4]  # seconds between consecutive attempts

    def __init__(self, source: str) -> None:
        self.source = source

    def fetch(self, url: str, params: dict | None = None) -> dict:
        """Fetch URL with exponential back-off retry policy. Returns parsed JSON dict.

        Retry policy:
          - Max 3 attempts total (not 3 retries on top of the first).
          - Delays between attempts: 1 s, 2 s (4 s delay is after the 3rd failure but
            we raise immediately, so effective inter-attempt delays are 1 s and 2 s).
          - On HTTP 401/403: log (source, timestamp), raise CollectorAuthError, zero retries.
          - On any other failure: log structured CollectorError per attempt, raise
            CollectorFetchError after exhaustion.
        """
        last_error: CollectorError | None = None
        max_attempts = len(self._RETRY_DELAYS)

        for attempt in range(1, max_attempts + 1):
            try:
                with httpx.Client() as client:
                    response = client.get(url, params=params)

                if response.status_code in (401, 403):
                    error = CollectorError(
                        source=self.source,
                        timestamp=datetime.now(timezone.utc).isoformat(),
                        raw_payload=response.text,
                        reason=f"HTTP {response.status_code}",
                        retries=0,
                    )
                    # OPERATOR ALERT: auth failure — no retry until credentials refreshed
                    logger.error(
                        "AUTH_ERROR source=%s ts=%s status=%s",
                        self.source,
                        error.timestamp,
                        response.status_code,
                    )
                    raise CollectorAuthError(error)

                if response.is_success:
                    return response.json()

                # Non-2xx, non-auth error — log structured error and schedule retry
                error = CollectorError(
                    source=self.source,
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    raw_payload=response.text,
                    reason=f"HTTP {response.status_code}",
                    retries=attempt,
                )
                last_error = error
                logger.warning(
                    "FETCH_ERROR source=%s ts=%s reason=%s attempt=%d/%d",
                    error.source,
                    error.timestamp,
                    error.reason,
                    attempt,
                    max_attempts,
                )

            except CollectorAuthError:
                raise
            except httpx.RequestError as exc:
                error = CollectorError(
                    source=self.source,
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    raw_payload=str(exc),
                    reason=str(exc),
                    retries=attempt,
                )
                last_error = error
                logger.warning(
                    "FETCH_ERROR source=%s ts=%s reason=%s attempt=%d/%d",
                    error.source,
                    error.timestamp,
                    error.reason,
                    attempt,
                    max_attempts,
                )

            # Sleep before next attempt (skip sleep after the last attempt)
            if attempt < max_attempts:
                time.sleep(self._RETRY_DELAYS[attempt - 1])

        raise CollectorFetchError(last_error)
