"""Real data collectors using yfinance, akshare, and multiple news sources."""

from __future__ import annotations

import hashlib
import logging
import uuid
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone, date
from urllib.parse import quote

import httpx

logger = logging.getLogger("collector.real")

_SEARCH_QUERIES = {
    "1072.HK": [
        "Dongfang Electric 1072.HK",
        "东方电气 股票",
        "Dongfang Electric power equipment China",
    ],
    "601012.SH": [
        "LONGi Green Energy 601012",
        "隆基绿能 股票",
        "LONGi solar panel China",
    ],
}


# ---------------------------------------------------------------------------
# OHLCV — yfinance (HK) + akshare (SH)
# ---------------------------------------------------------------------------

class RealOHLCVCollector:
    def __init__(self, store) -> None:
        self._store = store

    def collect(self, lookback_days: int = 180) -> int:
        from models import OHLCVRecord
        records = []
        records += self._fetch_hk("1072.HK", lookback_days)
        records += self._fetch_sh("601012.SH", lookback_days)
        if records:
            written = self._store.write_ohlcv(records)
            logger.info("OHLCV: wrote %d new records", written)
            return written
        return 0

    def _fetch_hk(self, ticker: str, lookback_days: int) -> list:
        from models import OHLCVRecord
        try:
            import yfinance as yf
            end = date.today()
            start = end - timedelta(days=lookback_days)
            raw = yf.Ticker(ticker).history(
                start=start.isoformat(),
                end=(end + timedelta(days=1)).isoformat(),
                auto_adjust=False,
            )
            if raw.empty:
                logger.warning("yfinance returned no data for %s", ticker)
                return []
            raw = raw.reset_index()
            raw.columns = [c.lower() for c in raw.columns]
            records = []
            for _, row in raw.iterrows():
                d = row["date"]
                d = d.date() if hasattr(d, "date") else d
                ts = int(datetime.combine(d, datetime.min.time(),
                                          tzinfo=timezone.utc).timestamp() * 1000)
                records.append(OHLCVRecord(
                    exchange="HKEX", ticker=ticker, timestamp=ts,
                    open=round(float(row["open"]), 6),
                    high=round(float(row["high"]), 6),
                    low=round(float(row["low"]), 6),
                    close=round(float(row["close"]), 6),
                    volume=int(row["volume"]), bar_type="1d",
                    source_job=str(uuid.uuid4()),
                ))
            logger.info("Fetched %d OHLCV rows for %s", len(records), ticker)
            return records
        except Exception as exc:
            logger.error("Failed to fetch HK OHLCV for %s: %s", ticker, exc)
            return []

    def _fetch_sh(self, ticker: str, lookback_days: int) -> list:
        from models import OHLCVRecord
        # Try akshare first, fall back to yfinance (.SS suffix)
        try:
            import akshare as ak
            symbol = ticker.split(".")[0]
            end = date.today()
            start = end - timedelta(days=lookback_days)
            raw = ak.stock_zh_a_hist(
                symbol=symbol, period="daily",
                start_date=start.strftime("%Y%m%d"),
                end_date=end.strftime("%Y%m%d"), adjust="",
            )
            if raw is None or raw.empty:
                raise RuntimeError("akshare returned no data")
            col_map = {"日期": "date", "开盘": "open", "最高": "high",
                       "最低": "low", "收盘": "close", "成交量": "volume"}
            raw = raw.rename(columns=col_map)
            records = []
            for _, row in raw.iterrows():
                d = row["date"]
                if hasattr(d, "date"):
                    d = d.date()
                elif isinstance(d, str):
                    d = date.fromisoformat(d)
                ts = int(datetime.combine(d, datetime.min.time(),
                                          tzinfo=timezone.utc).timestamp() * 1000)
                records.append(OHLCVRecord(
                    exchange="SSE", ticker=ticker, timestamp=ts,
                    open=round(float(row.get("open", 0)), 6),
                    high=round(float(row.get("high", 0)), 6),
                    low=round(float(row.get("low", 0)), 6),
                    close=round(float(row.get("close", 0)), 6),
                    volume=int(row.get("volume", 0)), bar_type="1d",
                    source_job=str(uuid.uuid4()),
                ))
            logger.info("Fetched %d OHLCV rows for %s via akshare", len(records), ticker)
            return records
        except Exception as exc:
            logger.warning("akshare failed for %s (%s), trying yfinance fallback", ticker, exc)

        # yfinance fallback — SSE tickers use .SS suffix on Yahoo Finance
        try:
            import yfinance as yf
            yf_symbol = ticker.replace(".SH", ".SS")
            end = date.today()
            start = end - timedelta(days=lookback_days)
            raw = yf.Ticker(yf_symbol).history(
                start=start.isoformat(),
                end=(end + timedelta(days=1)).isoformat(),
                auto_adjust=False,
            )
            if raw.empty:
                logger.warning("yfinance also returned no data for %s", yf_symbol)
                return []
            raw = raw.reset_index()
            raw.columns = [c.lower() for c in raw.columns]
            records = []
            for _, row in raw.iterrows():
                d = row["date"]
                d = d.date() if hasattr(d, "date") else d
                ts = int(datetime.combine(d, datetime.min.time(),
                                          tzinfo=timezone.utc).timestamp() * 1000)
                records.append(OHLCVRecord(
                    exchange="SSE", ticker=ticker, timestamp=ts,
                    open=round(float(row["open"]), 6),
                    high=round(float(row["high"]), 6),
                    low=round(float(row["low"]), 6),
                    close=round(float(row["close"]), 6),
                    volume=int(row["volume"]), bar_type="1d",
                    source_job=str(uuid.uuid4()),
                ))
            logger.info("Fetched %d OHLCV rows for %s via yfinance fallback", len(records), ticker)
            return records
        except Exception as exc:
            logger.error("Both akshare and yfinance failed for %s: %s", ticker, exc)
            return []


# ---------------------------------------------------------------------------
# News — yfinance built-in news API
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# News — Google News RSS + yfinance fallback
# ---------------------------------------------------------------------------

class RealNewsCollector:
    """Fetches news from Google News RSS (free, no auth) + yfinance."""

    def __init__(self, store) -> None:
        self._store = store

    def collect(self, lookback_days: int = 30) -> int:
        cutoff = datetime.now(timezone.utc) - timedelta(days=lookback_days)
        all_records = []

        # Google News RSS — works for any search query, no API key needed
        for ticker, queries in _SEARCH_QUERIES.items():
            for query in queries:
                encoded = quote(query)
                url = f"https://news.google.com/rss/search?q={encoded}&hl=en-US&gl=US&ceid=US:en"
                try:
                    with httpx.Client(
                        follow_redirects=True, timeout=30,
                        headers={"User-Agent": "Mozilla/5.0 (compatible; newsbot/1.0)"}
                    ) as client:
                        resp = client.get(url)
                        resp.raise_for_status()
                    articles = self._parse_rss(resp.text, ticker, cutoff, source="google_news")
                    all_records.extend(articles)
                    logger.info("Google News: %d articles for query '%s'", len(articles), query)
                except Exception as exc:
                    logger.warning("Google News failed for '%s': %s", query, exc)

        # yfinance built-in news as additional source
        for ticker, yf_symbol in [("1072.HK", "1072.HK"), ("601012.SH", "601012.SS")]:
            try:
                import yfinance as yf
                news_items = yf.Ticker(yf_symbol).news or []
                count = 0
                for item in news_items:
                    pub_ts = item.get("content", {}).get("pubDate") or item.get("providerPublishTime")
                    if isinstance(pub_ts, str):
                        try:
                            published_at = datetime.fromisoformat(pub_ts.replace("Z", "+00:00"))
                        except Exception:
                            published_at = datetime.now(timezone.utc)
                    elif isinstance(pub_ts, (int, float)):
                        published_at = datetime.fromtimestamp(pub_ts, tz=timezone.utc)
                    else:
                        published_at = datetime.now(timezone.utc)

                    if published_at < cutoff:
                        continue

                    content = item.get("content", item)
                    headline = (content.get("title") or item.get("title") or "").strip()
                    url = (content.get("canonicalUrl", {}).get("url")
                           if isinstance(content.get("canonicalUrl"), dict)
                           else content.get("url") or item.get("link") or "")
                    body = (content.get("summary") or content.get("description") or "").strip()

                    if not headline:
                        continue

                    article_id = hashlib.sha256(f"{url}|{ticker}".encode()).hexdigest()[:36]
                    from models import NewsRecord
                    all_records.append(NewsRecord(
                        article_id=article_id,
                        source_name="yahoo_finance",
                        headline=headline,
                        publication_ts=int(published_at.timestamp() * 1000),
                        body_text=body,
                        ticker_tags=[ticker],
                        raw_payload_ref=url,
                    ))
                    count += 1
                logger.info("yfinance news: %d articles for %s", count, ticker)
            except Exception as exc:
                logger.warning("yfinance news failed for %s: %s", ticker, exc)

        if not all_records:
            logger.warning("News: no articles fetched from any source")
            return 0

        seen: dict = {}
        for a in all_records:
            if a.article_id not in seen:
                seen[a.article_id] = a

        written = self._store.write_news(list(seen.values()))
        logger.info("News: wrote %d new articles (from %d unique)", written, len(seen))
        return written

    def _parse_rss(self, xml_text: str, ticker: str, cutoff: datetime,
                   source: str = "rss") -> list:
        from models import NewsRecord
        articles = []
        try:
            root = ET.fromstring(xml_text)
        except ET.ParseError:
            return articles

        channel = root.find("channel")
        if channel is None:
            return articles

        for item in channel.findall("item"):
            title_el = item.find("title")
            link_el = item.find("link")
            desc_el = item.find("description")
            pub_el = item.find("pubDate")

            if title_el is None or link_el is None:
                continue

            headline = (title_el.text or "").strip()
            url = (link_el.text or "").strip()
            body = (desc_el.text or "").strip() if desc_el is not None else ""

            # Strip HTML tags and entities from body
            import re, html
            body = html.unescape(re.sub(r"<[^>]+>", " ", body)).strip()
            body = re.sub(r"\s+", " ", body).strip()

            published_at = datetime.now(timezone.utc)
            if pub_el is not None and pub_el.text:
                try:
                    from email.utils import parsedate_to_datetime
                    published_at = parsedate_to_datetime(pub_el.text)
                    if published_at.tzinfo is None:
                        published_at = published_at.replace(tzinfo=timezone.utc)
                except Exception:
                    pass

            if published_at < cutoff:
                continue

            if not headline:
                continue

            article_id = hashlib.sha256(f"{url}|{ticker}".encode()).hexdigest()[:36]
            articles.append(NewsRecord(
                article_id=article_id,
                source_name=source,
                headline=headline,
                publication_ts=int(published_at.timestamp() * 1000),
                body_text=body if body else headline,
                ticker_tags=[ticker],
                raw_payload_ref=url,
            ))
        return articles
