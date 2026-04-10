"""News scraper for fetching financial articles from multiple sources.

Sources: Reuters (RSS), Bloomberg (stub), Caixin (stub), 财联社 (stub).
Uses httpx for HTTP requests with per-source adapter pattern.
"""

from __future__ import annotations

import hashlib
import logging
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Protocol

import httpx

from src.models.article_store import ArticleStore
from src.models.models import Article

logger = logging.getLogger(__name__)

TICKERS = ["1072.HK", "601012.SH"]

# Ticker search terms for query construction
TICKER_SEARCH_TERMS: dict[str, list[str]] = {
    "1072.HK": ["Dongfang Electric", "东方电气", "1072.HK"],
    "601012.SH": ["LONGi Green Energy", "隆基绿能", "601012.SH"],
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_article_id(ticker: str, url: str) -> str:
    """SHA-256 hash of (ticker, url) used as primary dedup key."""
    raw = f"{ticker}|{url}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _make_headline_id(ticker: str, headline: str, date: datetime) -> str:
    """Secondary dedup key: SHA-256 of (ticker, headline, date-truncated-to-day)."""
    day_str = date.strftime("%Y-%m-%d")
    raw = f"{ticker}|{headline}|{day_str}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------

@dataclass
class ScraperResult:
    articles: list[Article]
    inserted: int
    errors: list[dict]


# ---------------------------------------------------------------------------
# Source adapter protocol
# ---------------------------------------------------------------------------

class SourceAdapter(Protocol):
    """Protocol that every per-source adapter must satisfy."""

    source_name: str

    def fetch(self, ticker: str, lookback_days: int) -> list[Article]:
        ...


# ---------------------------------------------------------------------------
# Reuters adapter (RSS feed)
# ---------------------------------------------------------------------------

class ReutersAdapter:
    """Fetches articles from Reuters RSS feeds.

    Reuters provides public RSS feeds. We query the search RSS endpoint
    with ticker-related keywords.
    """

    source_name = "Reuters"

    # Reuters search RSS endpoint
    _RSS_URL = "https://feeds.reuters.com/reuters/businessNews"

    def __init__(self, client: httpx.Client) -> None:
        self._client = client

    def fetch(self, ticker: str, lookback_days: int) -> list[Article]:
        articles: list[Article] = []
        cutoff = datetime.now(timezone.utc) - timedelta(days=lookback_days)
        search_terms = TICKER_SEARCH_TERMS.get(ticker, [ticker])

        for term in search_terms:
            try:
                url = f"https://feeds.reuters.com/reuters/businessNews?q={term}"
                resp = self._client.get(
                    self._RSS_URL,
                    params={"q": term},
                    timeout=30.0,
                )
                resp.raise_for_status()
                articles.extend(
                    self._parse_rss(resp.text, ticker, cutoff)
                )
            except httpx.HTTPStatusError as exc:
                logger.warning(
                    "Reuters fetch failed",
                    extra={
                        "source": self.source_name,
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "http_status": exc.response.status_code,
                        "ticker": ticker,
                        "term": term,
                    },
                )
                raise
            except httpx.RequestError as exc:
                logger.warning(
                    "Reuters request error",
                    extra={
                        "source": self.source_name,
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "http_status": None,
                        "ticker": ticker,
                        "error": str(exc),
                    },
                )
                raise

        return articles

    def _parse_rss(
        self, xml_text: str, ticker: str, cutoff: datetime
    ) -> list[Article]:
        articles: list[Article] = []
        try:
            root = ET.fromstring(xml_text)
        except ET.ParseError as exc:
            logger.warning("Reuters RSS parse error: %s", exc)
            return articles

        ns = {"dc": "http://purl.org/dc/elements/1.1/"}
        channel = root.find("channel")
        if channel is None:
            return articles

        for item in channel.findall("item"):
            title_el = item.find("title")
            link_el = item.find("link")
            desc_el = item.find("description")
            pub_date_el = item.find("pubDate")

            if title_el is None or link_el is None:
                continue

            headline = (title_el.text or "").strip()
            url = (link_el.text or "").strip()
            body_snippet = (desc_el.text or "").strip() if desc_el is not None else ""

            published_at = datetime.now(timezone.utc)
            if pub_date_el is not None and pub_date_el.text:
                try:
                    from email.utils import parsedate_to_datetime
                    published_at = parsedate_to_datetime(pub_date_el.text)
                    if published_at.tzinfo is None:
                        published_at = published_at.replace(tzinfo=timezone.utc)
                except Exception:
                    pass

            if published_at < cutoff:
                continue

            article_id = _make_article_id(ticker, url)
            articles.append(
                Article(
                    id=article_id,
                    ticker=ticker,
                    source=self.source_name,
                    headline=headline,
                    body_snippet=body_snippet,
                    published_at=published_at,
                    url=url,
                )
            )

        return articles


# ---------------------------------------------------------------------------
# Bloomberg adapter (stub — no free public API)
# ---------------------------------------------------------------------------

class BloombergAdapter:
    """Bloomberg news adapter.

    TODO: Bloomberg does not provide a free public API. To use this adapter
    in production, integrate with the Bloomberg Terminal API (blpapi) or
    Bloomberg Enterprise Data. For now, this adapter returns an empty list
    and logs a warning.
    """

    source_name = "Bloomberg"

    def __init__(self, client: httpx.Client) -> None:
        self._client = client

    def fetch(self, ticker: str, lookback_days: int) -> list[Article]:
        logger.info(
            "Bloomberg adapter is a stub — no free public API available. "
            "Integrate blpapi or Bloomberg Enterprise Data for production use.",
            extra={"source": self.source_name, "ticker": ticker},
        )
        return []


# ---------------------------------------------------------------------------
# Caixin adapter (stub — requires subscription)
# ---------------------------------------------------------------------------

class CaixinAdapter:
    """Caixin news adapter.

    TODO: Caixin (财新) requires a paid subscription for API access.
    To use this adapter in production, integrate with the Caixin Data API
    using your subscription credentials. For now, this adapter returns an
    empty list and logs a warning.
    """

    source_name = "Caixin"

    def __init__(self, client: httpx.Client) -> None:
        self._client = client

    def fetch(self, ticker: str, lookback_days: int) -> list[Article]:
        logger.info(
            "Caixin adapter is a stub — subscription required. "
            "Integrate Caixin Data API with credentials for production use.",
            extra={"source": self.source_name, "ticker": ticker},
        )
        return []


# ---------------------------------------------------------------------------
# 财联社 (CLS) adapter — uses public RSS/API where available
# ---------------------------------------------------------------------------

class CLSAdapter:
    """财联社 (Cailian Press / CLS) news adapter.

    财联社 provides a public news feed. We attempt to fetch from their
    public endpoints. If unavailable, we return an empty list gracefully.

    TODO: Replace the endpoint URL with the official 财联社 API endpoint
    once credentials are obtained. The current implementation attempts
    a public RSS/JSON endpoint and falls back gracefully on failure.
    """

    source_name = "财联社"

    # Public endpoint — replace with official API URL when available
    _BASE_URL = "https://www.cls.cn/api/sw"

    def __init__(self, client: httpx.Client) -> None:
        self._client = client

    def fetch(self, ticker: str, lookback_days: int) -> list[Article]:
        """Attempt to fetch from 财联社 public endpoint.

        Returns an empty list if the endpoint is unavailable, logging
        the failure details.
        """
        articles: list[Article] = []
        search_terms = TICKER_SEARCH_TERMS.get(ticker, [ticker])
        cutoff = datetime.now(timezone.utc) - timedelta(days=lookback_days)

        for term in search_terms:
            try:
                resp = self._client.get(
                    self._BASE_URL,
                    params={"keyword": term, "type": 1, "rn": 50},
                    timeout=30.0,
                    headers={"User-Agent": "Mozilla/5.0"},
                )
                resp.raise_for_status()
                data = resp.json()
                articles.extend(self._parse_response(data, ticker, cutoff))
            except httpx.HTTPStatusError as exc:
                logger.warning(
                    "财联社 fetch failed",
                    extra={
                        "source": self.source_name,
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "http_status": exc.response.status_code,
                        "ticker": ticker,
                    },
                )
                raise
            except (httpx.RequestError, ValueError) as exc:
                logger.warning(
                    "财联社 request/parse error",
                    extra={
                        "source": self.source_name,
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "http_status": None,
                        "ticker": ticker,
                        "error": str(exc),
                    },
                )
                raise

        return articles

    def _parse_response(
        self, data: dict, ticker: str, cutoff: datetime
    ) -> list[Article]:
        articles: list[Article] = []
        items = data.get("data", {}).get("roll_data", [])
        if not isinstance(items, list):
            return articles

        for item in items:
            headline = str(item.get("title", "")).strip()
            url = str(item.get("share_url", item.get("id", ""))).strip()
            body_snippet = str(item.get("brief", "")).strip()

            if not headline or not url:
                continue

            ts = item.get("ctime", 0)
            try:
                published_at = datetime.fromtimestamp(int(ts), tz=timezone.utc)
            except (ValueError, TypeError, OSError):
                published_at = datetime.now(timezone.utc)

            if published_at < cutoff:
                continue

            article_id = _make_article_id(ticker, url)
            articles.append(
                Article(
                    id=article_id,
                    ticker=ticker,
                    source=self.source_name,
                    headline=headline,
                    body_snippet=body_snippet,
                    published_at=published_at,
                    url=url,
                )
            )

        return articles


# ---------------------------------------------------------------------------
# Main NewsScraper
# ---------------------------------------------------------------------------

class NewsScraper:
    """Fetches financial news articles for configured tickers from multiple sources.

    Deduplication strategy:
    - Primary key: SHA-256(ticker + url) — stored as Article.id
    - Secondary check: same (ticker, headline, date) within 24 hours

    On source failure: logs {source, timestamp, http_status} and continues
    fetching from remaining sources.

    Parameters
    ----------
    store:
        ArticleStore instance for persisting articles.
    tickers:
        List of ticker symbols to fetch news for.
    lookback_days:
        Number of days to look back when fetching articles.
    """

    def __init__(
        self,
        store: ArticleStore,
        tickers: list[str] | None = None,
        lookback_days: int = 180,
    ) -> None:
        self._store = store
        self._tickers = tickers or TICKERS
        self._lookback_days = lookback_days
        self._client = httpx.Client(follow_redirects=True)
        self._adapters: list[SourceAdapter] = [
            ReutersAdapter(self._client),
            BloombergAdapter(self._client),
            CaixinAdapter(self._client),
            CLSAdapter(self._client),
        ]

    def close(self) -> None:
        """Close the underlying HTTP client."""
        self._client.close()

    def __enter__(self) -> "NewsScraper":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fetch(self, ticker: str, lookback_days: int = 180) -> list[Article]:
        """Fetch articles for a single ticker from all sources.

        Applies deduplication before returning. Does NOT persist to store —
        call ``run_all()`` or manually call ``store.upsert()`` to persist.

        Parameters
        ----------
        ticker:
            Ticker symbol, e.g. "1072.HK".
        lookback_days:
            Rolling lookback window in days.

        Returns
        -------
        list[Article]
            Deduplicated list of articles from all sources.
        """
        all_articles: list[Article] = []
        errors: list[dict] = []

        for adapter in self._adapters:
            try:
                fetched = adapter.fetch(ticker, lookback_days)
                all_articles.extend(fetched)
                logger.info(
                    "Fetched %d articles from %s for %s",
                    len(fetched),
                    adapter.source_name,
                    ticker,
                )
            except (httpx.HTTPStatusError, httpx.RequestError) as exc:
                http_status = (
                    exc.response.status_code
                    if isinstance(exc, httpx.HTTPStatusError)
                    else None
                )
                error_info = {
                    "source": adapter.source_name,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "http_status": http_status,
                    "ticker": ticker,
                }
                logger.warning("Source failure: %s", error_info)
                errors.append(error_info)
            except Exception as exc:
                error_info = {
                    "source": adapter.source_name,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "http_status": None,
                    "ticker": ticker,
                    "error": str(exc),
                }
                logger.warning("Unexpected source error: %s", error_info)
                errors.append(error_info)

        return self._deduplicate(all_articles)

    def run_all(self) -> ScraperResult:
        """Fetch articles for all configured tickers and persist to the store.

        Returns
        -------
        ScraperResult
            Contains all fetched articles, inserted count, and any errors.
        """
        all_articles: list[Article] = []
        all_errors: list[dict] = []

        for ticker in self._tickers:
            articles = self.fetch(ticker, self._lookback_days)
            all_articles.extend(articles)

        inserted = self._store.upsert(all_articles)

        return ScraperResult(
            articles=all_articles,
            inserted=inserted,
            errors=all_errors,
        )

    # ------------------------------------------------------------------
    # Deduplication
    # ------------------------------------------------------------------

    def _deduplicate(self, articles: list[Article]) -> list[Article]:
        """Apply two-level deduplication to a list of articles.

        Level 1 (primary): SHA-256(ticker + url) — same id → keep earliest.
        Level 2 (secondary): same (ticker, headline, date) within 24 h → keep earliest.

        Parameters
        ----------
        articles:
            Raw list of articles (may contain duplicates).

        Returns
        -------
        list[Article]
            Deduplicated list, retaining the earliest record per duplicate group.
        """
        # Sort by published_at ascending so we always keep the earliest
        sorted_articles = sorted(
            articles,
            key=lambda a: (
                a.published_at
                if a.published_at.tzinfo is not None
                else a.published_at.replace(tzinfo=timezone.utc)
            ),
        )

        # Level 1: primary key dedup (ticker + url hash)
        seen_ids: dict[str, Article] = {}
        for article in sorted_articles:
            if article.id not in seen_ids:
                seen_ids[article.id] = article
            # If already seen, the existing one is earlier (sorted ascending)

        # Level 2: secondary dedup — same (ticker, headline, date) within 24 h
        result: list[Article] = []
        seen_headline_keys: dict[str, Article] = {}

        for article in seen_ids.values():
            pub_dt = article.published_at
            if pub_dt.tzinfo is None:
                pub_dt = pub_dt.replace(tzinfo=timezone.utc)

            # Build secondary key using the article's date (day granularity)
            sec_key = _make_headline_id(article.ticker, article.headline, pub_dt)

            if sec_key in seen_headline_keys:
                existing = seen_headline_keys[sec_key]
                existing_dt = existing.published_at
                if existing_dt.tzinfo is None:
                    existing_dt = existing_dt.replace(tzinfo=timezone.utc)

                # Only treat as duplicate if within 24 hours
                if abs((pub_dt - existing_dt).total_seconds()) <= 86400:
                    # Keep the earlier one (already sorted, so existing is earlier)
                    continue
                else:
                    # More than 24 h apart — treat as distinct articles
                    result.append(article)
                    seen_headline_keys[sec_key] = article
            else:
                seen_headline_keys[sec_key] = article
                result.append(article)

        return result
