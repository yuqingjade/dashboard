"""SQLite-backed persistent store for Article objects."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from src.models.models import Article

_DDL = """
CREATE TABLE IF NOT EXISTS articles (
    id              TEXT PRIMARY KEY,
    ticker          TEXT NOT NULL,
    source          TEXT NOT NULL,
    headline        TEXT NOT NULL,
    body_snippet    TEXT,
    published_at    TEXT NOT NULL,
    url             TEXT NOT NULL,
    theme           TEXT,
    sentiment_score REAL,
    created_at      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_articles_ticker_date ON articles(ticker, published_at);
"""


def _row_to_article(row: sqlite3.Row) -> Article:
    return Article(
        id=row["id"],
        ticker=row["ticker"],
        source=row["source"],
        headline=row["headline"],
        body_snippet=row["body_snippet"] or "",
        published_at=datetime.fromisoformat(row["published_at"]),
        url=row["url"],
        theme=row["theme"],
        sentiment_score=row["sentiment_score"],
    )


class ArticleStore:
    """Persistent storage for raw and processed articles backed by SQLite.

    Parameters
    ----------
    db_path:
        Path to the SQLite database file.  Pass ``":memory:"`` for an
        in-memory database (useful in tests).
    """

    def __init__(self, db_path: str | Path = "data/articles.db") -> None:
        self._db_path = str(db_path)
        self._conn: Optional[sqlite3.Connection] = None
        self._ensure_schema()

    # ------------------------------------------------------------------
    # Connection management
    # ------------------------------------------------------------------

    def _get_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
        return self._conn

    def _ensure_schema(self) -> None:
        conn = self._get_conn()
        conn.executescript(_DDL)
        conn.commit()

    def close(self) -> None:
        """Close the underlying database connection."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def upsert(self, articles: list[Article]) -> int:
        """Insert articles, ignoring duplicates (deduplication on ``id``).

        When two articles share the same ``id`` (SHA-256 of ticker+url),
        the one with the *earlier* ``published_at`` is retained.

        Returns
        -------
        int
            Number of newly inserted rows.
        """
        if not articles:
            return 0

        conn = self._get_conn()
        now_iso = datetime.now(timezone.utc).isoformat()

        inserted = 0
        for article in articles:
            published_iso = (
                article.published_at.isoformat()
                if isinstance(article.published_at, datetime)
                else str(article.published_at)
            )

            # Check if a record with this id already exists
            existing = conn.execute(
                "SELECT published_at FROM articles WHERE id = ?", (article.id,)
            ).fetchone()

            if existing is not None:
                # Keep the earliest published_at; update if incoming is earlier
                existing_dt = datetime.fromisoformat(existing["published_at"])
                incoming_dt = article.published_at
                # Normalise timezone awareness for comparison
                if incoming_dt.tzinfo is None:
                    incoming_dt = incoming_dt.replace(tzinfo=timezone.utc)
                if existing_dt.tzinfo is None:
                    existing_dt = existing_dt.replace(tzinfo=timezone.utc)
                if incoming_dt < existing_dt:
                    conn.execute(
                        """
                        UPDATE articles
                        SET ticker=?, source=?, headline=?, body_snippet=?,
                            published_at=?, url=?, theme=?, sentiment_score=?
                        WHERE id=?
                        """,
                        (
                            article.ticker,
                            article.source,
                            article.headline,
                            article.body_snippet,
                            published_iso,
                            article.url,
                            article.theme,
                            article.sentiment_score,
                            article.id,
                        ),
                    )
                # Either way, not a new insert
                continue

            conn.execute(
                """
                INSERT INTO articles
                    (id, ticker, source, headline, body_snippet,
                     published_at, url, theme, sentiment_score, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    article.id,
                    article.ticker,
                    article.source,
                    article.headline,
                    article.body_snippet,
                    published_iso,
                    article.url,
                    article.theme,
                    article.sentiment_score,
                    now_iso,
                ),
            )
            inserted += 1

        conn.commit()
        return inserted

    def query(self, ticker: str, since: datetime) -> list[Article]:
        """Return all articles for *ticker* published on or after *since*."""
        since_iso = since.isoformat()
        conn = self._get_conn()
        rows = conn.execute(
            """
            SELECT * FROM articles
            WHERE ticker = ? AND published_at >= ?
            ORDER BY published_at ASC
            """,
            (ticker, since_iso),
        ).fetchall()
        return [_row_to_article(r) for r in rows]

    def purge_old(self, retention_days: int = 180) -> int:
        """Delete articles older than *retention_days* days.

        Returns
        -------
        int
            Number of rows deleted.
        """
        from datetime import timedelta

        cutoff = datetime.now(timezone.utc) - timedelta(days=retention_days)
        cutoff_iso = cutoff.isoformat()
        conn = self._get_conn()
        cursor = conn.execute(
            "DELETE FROM articles WHERE published_at < ?", (cutoff_iso,)
        )
        conn.commit()
        return cursor.rowcount
