"""News collector using Google Gemini API.

Generates realistic financial news articles spread across 5 years
covering all 5 themes for both tickers.
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timedelta, timezone

import httpx

logger = logging.getLogger("collector.gemini")

GEMINI_API_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent"

THEMES = ["Policy", "Orders/Backlog", "Earnings", "Macro", "Competition"]

_TICKER_CONTEXT = {
    "1072.HK": {
        "name": "Dongfang Electric Corporation",
        "description": "Chinese power equipment manufacturer, major supplier of UHV transformers, turbines, and nuclear equipment",
        "theme_hints": {
            "Policy": "government energy policy, UHV grid approvals, renewable energy targets, NDRC announcements",
            "Orders/Backlog": "power equipment orders, UHV transformer contracts, turbine supply agreements, backlog growth",
            "Earnings": "quarterly revenue, profit margins, EPS, annual results, dividend announcements",
            "Macro": "China electricity demand, power grid investment, energy transition, GDP growth impact",
            "Competition": "competition from TBEA, Siemens, ABB, market share in power equipment sector",
        },
    },
    "601012.SH": {
        "name": "LONGi Green Energy Technology",
        "description": "World's largest solar panel manufacturer, produces monocrystalline silicon wafers and modules",
        "theme_hints": {
            "Policy": "solar subsidy policy, renewable energy mandates, trade tariffs, carbon neutrality targets",
            "Orders/Backlog": "solar module orders, utility-scale project contracts, overseas expansion deals",
            "Earnings": "quarterly revenue, ASP pressure on margins, shipment volume, annual results",
            "Macro": "solar module pricing trends, polysilicon costs, global solar installation growth",
            "Competition": "competition from Jinko Solar, Trina Solar, Canadian Solar, price war dynamics",
        },
    },
}


class GeminiNewsCollector:
    """Generates 5 years of financial news articles using Gemini."""

    def __init__(self, store, api_key: str) -> None:
        self._store = store
        self._api_key = api_key

    def collect(self) -> int:
        """Generate articles for all tickers and themes, spread over 5 years."""
        all_records = []

        for ticker, ctx in _TICKER_CONTEXT.items():
            for theme in THEMES:
                try:
                    records = self._generate_theme_articles(ticker, ctx, theme)
                    all_records.extend(records)
                    logger.info("Gemini: %d articles for %s / %s", len(records), ticker, theme)
                except Exception as exc:
                    logger.error("Gemini failed for %s / %s: %s", ticker, theme, exc)

        if not all_records:
            logger.warning("Gemini: no articles generated")
            return 0

        seen: dict = {}
        for a in all_records:
            if a.article_id not in seen:
                seen[a.article_id] = a

        written = self._store.write_news(list(seen.values()))
        logger.info("Gemini: wrote %d new articles total", written)
        return written

    def _generate_theme_articles(self, ticker: str, ctx: dict, theme: str) -> list:
        from models import NewsRecord

        hints = ctx["theme_hints"][theme]
        prompt = f"""You are a financial news analyst generating historical news data.

Generate exactly 20 realistic news headlines and summaries for {ctx['name']} (ticker: {ticker}).
{ctx['description']}.

Theme: {theme}
Focus on: {hints}

Spread the articles across the last 5 years (2021-2026). Make each article specific, realistic, and varied.
Include specific numbers, dates, and named entities where appropriate.

Return ONLY a valid JSON array, no markdown, no explanation:
[
  {{
    "headline": "specific headline here",
    "summary": "2-3 sentence summary with specific details",
    "days_ago": 30
  }}
]

Use days_ago values spread from 1 to 1825 (5 years). Vary them realistically."""

        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.8, "maxOutputTokens": 8192},
        }

        with httpx.Client(timeout=90) as client:
            resp = client.post(
                GEMINI_API_URL,
                params={"key": self._api_key},
                json=payload,
                headers={"Content-Type": "application/json"},
            )
            resp.raise_for_status()

        data = resp.json()
        text = data["candidates"][0]["content"]["parts"][0]["text"].strip()

        # Strip markdown fences
        if "```" in text:
            parts = text.split("```")
            for part in parts:
                part = part.strip()
                if part.startswith("json"):
                    part = part[4:].strip()
                if part.startswith("["):
                    text = part
                    break

        articles_data = json.loads(text)
        records = []
        now = datetime.now(timezone.utc)

        for item in articles_data:
            headline = str(item.get("headline", "")).strip()
            summary = str(item.get("summary", "")).strip()
            days_ago = max(1, int(item.get("days_ago", 30)))
            published_at = now - timedelta(days=days_ago)

            if not headline:
                continue

            article_id = hashlib.sha256(
                f"{ticker}|{theme}|{headline}".encode()
            ).hexdigest()[:36]

            records.append(NewsRecord(
                article_id=article_id,
                source_name="gemini_generated",
                headline=headline,
                publication_ts=int(published_at.timestamp() * 1000),
                body_text=summary if summary else headline,
                ticker_tags=[ticker],
                raw_payload_ref=f"gemini://{ticker}/{theme}/{article_id}",
            ))

        return records
