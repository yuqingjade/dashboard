"""Clustering Engine — theme classification and TF-IDF keyword extraction.

Assigns each article to exactly one of the five Themes:
  Policy, Orders/Backlog, Earnings, Macro, Competition

Primary strategy: LLM zero-shot classification (OpenAI / Claude).
Fallback strategy: sentence-embedding cosine similarity.

Validates: Requirements 2.1, 2.2, 2.3, 2.4
"""

from __future__ import annotations

import logging
import os
from collections import defaultdict
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.models.models import Article

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

THEMES = ["Policy", "Orders/Backlog", "Earnings", "Macro", "Competition"]
INSUFFICIENT_DATA = "Insufficient Data"
MIN_ARTICLES_FOR_KEYWORDS = 5
TOP_N_KEYWORDS = 10

# Seed phrases used for embedding-based fallback classification
_THEME_SEED_PHRASES: dict[str, str] = {
    "Policy": (
        "government policy regulation subsidy renewable energy approval permit"
    ),
    "Orders/Backlog": (
        "order backlog contract win procurement delivery supply agreement"
    ),
    "Earnings": (
        "earnings revenue profit loss quarterly results financial performance"
    ),
    "Macro": (
        "macroeconomic GDP interest rate inflation economic growth market outlook"
    ),
    "Competition": (
        "competition competitor market share pricing rivalry industry landscape"
    ),
}

# LLM prompt template
_CLASSIFY_PROMPT = (
    "You are a financial news classifier. Classify the following article into "
    "exactly one of these themes: Policy, Orders/Backlog, Earnings, Macro, Competition.\n\n"
    "Article headline: {headline}\n"
    "Article snippet: {snippet}\n\n"
    "Respond with only the theme name, nothing else."
)


# ---------------------------------------------------------------------------
# ClusteringEngine
# ---------------------------------------------------------------------------


class ClusteringEngine:
    """Classifies articles into themes and extracts TF-IDF keywords."""

    # Class-level cache so the model is loaded only once per process
    _shared_embedding_model: Any = None
    _shared_theme_embeddings: Any = None

    def __init__(self) -> None:
        self._tfidf_vectorizer: TfidfVectorizer | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def classify(self, articles: list[Article]) -> list[Article]:
        """Assign exactly one Theme to each article (mutates article.theme in-place).

        Uses LLM zero-shot classification as primary strategy.
        Falls back to sentence-embedding cosine similarity when LLM is unavailable.
        """
        if not articles:
            return articles

        use_llm = self._llm_available()

        if use_llm:
            # LLM path: classify one by one
            for article in articles:
                try:
                    article.theme = self._classify_llm(article)
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "LLM classification failed for article %s: %s; using embedding fallback",
                        article.id, exc,
                    )
                    article.theme = self._classify_embedding_single(article)
        else:
            # Embedding path: batch encode for efficiency
            self._classify_batch_embedding(articles)

        return articles

    def extract_keywords(
        self, articles: list[Article]
    ) -> dict[str, dict[str, list[str] | str]]:
        """Extract top-10 TF-IDF keywords per (ticker, theme) pair.

        Returns:
            {ticker: {theme: [kw1, kw2, ...] | "Insufficient Data"}}

        Any (ticker, theme) pair with fewer than 5 articles returns
        "Insufficient Data" instead of a keyword list.
        """
        # Group articles by (ticker, theme)
        groups: dict[str, dict[str, list[Article]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for article in articles:
            if article.theme is None:
                continue
            groups[article.ticker][article.theme].append(article)

        result: dict[str, dict[str, list[str] | str]] = {}

        for ticker, theme_map in groups.items():
            result[ticker] = {}
            for theme, theme_articles in theme_map.items():
                if len(theme_articles) < MIN_ARTICLES_FOR_KEYWORDS:
                    result[ticker][theme] = INSUFFICIENT_DATA
                else:
                    result[ticker][theme] = self._tfidf_keywords(theme_articles)

        return result

    # ------------------------------------------------------------------
    # LLM classification
    # ------------------------------------------------------------------

    def _llm_available(self) -> bool:
        """Return True if an LLM API key is configured."""
        return bool(
            os.environ.get("OPENAI_API_KEY") or os.environ.get("ANTHROPIC_API_KEY")
        )

    def _classify_llm(self, article: Article) -> str:
        """Classify a single article using the configured LLM API."""
        prompt = _CLASSIFY_PROMPT.format(
            headline=article.headline,
            snippet=article.body_snippet or "",
        )

        if os.environ.get("OPENAI_API_KEY"):
            return self._classify_openai(prompt)
        elif os.environ.get("ANTHROPIC_API_KEY"):
            return self._classify_claude(prompt)
        raise RuntimeError("No LLM API key available")

    def _classify_openai(self, prompt: str) -> str:
        """Call OpenAI chat completion and parse the theme."""
        import openai  # type: ignore[import]

        client = openai.OpenAI()
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=20,
            temperature=0,
        )
        raw = response.choices[0].message.content.strip()
        return self._parse_theme(raw)

    def _classify_claude(self, prompt: str) -> str:
        """Call Anthropic Claude and parse the theme."""
        import anthropic  # type: ignore[import]

        client = anthropic.Anthropic()
        message = client.messages.create(
            model="claude-3-haiku-20240307",
            max_tokens=20,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = message.content[0].text.strip()
        return self._parse_theme(raw)

    def _parse_theme(self, raw: str) -> str:
        """Map raw LLM output to a canonical theme name."""
        for theme in THEMES:
            if theme.lower() in raw.lower():
                return theme
        # Fuzzy fallback: pick the theme whose name appears as a substring
        raw_lower = raw.lower()
        for theme in THEMES:
            if any(word in raw_lower for word in theme.lower().split("/")):
                return theme
        logger.warning("LLM returned unrecognised theme %r; falling back to embedding", raw)
        raise ValueError(f"Unrecognised theme: {raw!r}")

    # ------------------------------------------------------------------
    # Embedding-based fallback classification
    # ------------------------------------------------------------------

    def _get_embedding_model(self) -> Any:
        """Lazy-load the sentence-transformer model (class-level cache)."""
        if ClusteringEngine._shared_embedding_model is None:
            try:
                from sentence_transformers import SentenceTransformer  # type: ignore[import]

                ClusteringEngine._shared_embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
                seed_texts = list(_THEME_SEED_PHRASES.values())
                ClusteringEngine._shared_theme_embeddings = (
                    ClusteringEngine._shared_embedding_model.encode(seed_texts)
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("sentence-transformers unavailable (%s); using TF-IDF fallback", exc)
                ClusteringEngine._shared_embedding_model = "tfidf"
                ClusteringEngine._shared_theme_embeddings = None
        return ClusteringEngine._shared_embedding_model

    def _classify_embedding(self, article: Article) -> str:
        """Classify a single article using cosine similarity against theme seed phrases."""
        return self._classify_embedding_single(article)

    def _classify_embedding_single(self, article: Article) -> str:
        """Classify a single article using cosine similarity against theme seed phrases."""
        model = self._get_embedding_model()
        text = f"{article.headline} {article.body_snippet or ''}".strip()

        if model == "tfidf":
            return self._classify_tfidf_cosine(text)

        # sentence-transformers path
        article_emb = model.encode([text])
        sims = cosine_similarity(article_emb, ClusteringEngine._shared_theme_embeddings)[0]
        best_idx = int(sims.argmax())
        return THEMES[best_idx]

    def _classify_batch_embedding(self, articles: list[Article]) -> None:
        """Classify all articles in a single batch encode call (much faster)."""
        model = self._get_embedding_model()
        texts = [
            f"{a.headline} {a.body_snippet or ''}".strip() for a in articles
        ]

        if model == "tfidf":
            for article, text in zip(articles, texts):
                article.theme = self._classify_tfidf_cosine(text)
            return

        # Batch encode all articles at once
        article_embs = model.encode(texts, batch_size=64, show_progress_bar=False)
        sims = cosine_similarity(article_embs, ClusteringEngine._shared_theme_embeddings)
        for article, sim_row in zip(articles, sims):
            article.theme = THEMES[int(sim_row.argmax())]

    def _classify_tfidf_cosine(self, text: str) -> str:
        """Pure TF-IDF cosine similarity fallback (no neural model required)."""
        seed_texts = list(_THEME_SEED_PHRASES.values())
        corpus = seed_texts + [text]
        vectorizer = TfidfVectorizer()
        tfidf_matrix = vectorizer.fit_transform(corpus)
        article_vec = tfidf_matrix[-1]
        seed_vecs = tfidf_matrix[: len(seed_texts)]
        sims = cosine_similarity(article_vec, seed_vecs)[0]
        best_idx = int(sims.argmax())
        return THEMES[best_idx]

    # ------------------------------------------------------------------
    # TF-IDF keyword extraction
    # ------------------------------------------------------------------

    def _tfidf_keywords(self, articles: list[Article]) -> list[str]:
        """Extract top-N keywords from a list of articles using TF-IDF."""
        corpus = [
            f"{a.headline} {a.body_snippet or ''}".strip() for a in articles
        ]
        vectorizer = TfidfVectorizer(
            max_features=500,
            stop_words="english",
            ngram_range=(1, 2),
            token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b",  # letters only, min 2 chars
        )
        try:
            tfidf_matrix = vectorizer.fit_transform(corpus)
        except ValueError:
            # Empty vocabulary (e.g. all stop words)
            return []

        # Sum TF-IDF scores across all documents in the group
        scores = tfidf_matrix.sum(axis=0).A1
        feature_names = vectorizer.get_feature_names_out()
        top_indices = scores.argsort()[::-1][:TOP_N_KEYWORDS]
        return [feature_names[i] for i in top_indices]
