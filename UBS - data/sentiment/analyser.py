"""Sentiment analyser using FinBERT for financial text classification."""

from __future__ import annotations

import logging
import time
from typing import Optional

from models import EntityScore, SentimentRequest, SentimentResult

logger = logging.getLogger(__name__)

TARGET_TICKERS = ["1072.HK", "601012.SH"]


class SentimentAnalyser:
    MAX_TOKENS = 512
    MODEL_VERSION = "finbert-v1"

    def __init__(self, model_version: str = MODEL_VERSION, pipeline=None):
        self.model_version = model_version
        self._pipeline = pipeline

    def _get_pipeline(self):
        if self._pipeline is None:
            from transformers import pipeline as hf_pipeline
            self._pipeline = hf_pipeline(
                "text-classification", model="ProsusAI/finbert"
            )
        return self._pipeline

    def _tokenize_and_maybe_truncate(self, text: str, document_id: str) -> str:
        """Return text, truncated to MAX_TOKENS tokens if necessary."""
        pipe = self._get_pipeline()
        tokenizer = pipe.tokenizer
        tokens = tokenizer.encode(text, add_special_tokens=False)
        if len(tokens) > self.MAX_TOKENS:
            logger.warning(
                "TRUNCATED document_id=%s original_tokens=%d",
                document_id,
                len(tokens),
            )
            tokens = tokens[: self.MAX_TOKENS]
            text = tokenizer.decode(tokens, skip_special_tokens=True)
        return text

    def _run_pipeline(self, text: str) -> float:
        """Run pipeline on text and return a score in [-1.0, 1.0]."""
        pipe = self._get_pipeline()
        result = pipe(text)[0]
        label: str = result["label"].lower()
        raw_score: float = float(result["score"])
        if label == "positive":
            overall = raw_score
        elif label == "negative":
            overall = -raw_score
        else:
            overall = 0.0
        return max(-1.0, min(1.0, overall))

    def _sentences_containing(self, text: str, ticker: str) -> str:
        """Return the sentence(s) from text that contain the ticker."""
        import re
        # Split on sentence-ending punctuation followed by whitespace/end-of-string
        # to avoid splitting on dots inside tickers like "1072.HK"
        sentences = re.split(r"(?<=[.!?])\s+", text.replace("\n", " "))
        matching = [s.strip() for s in sentences if ticker in s]
        return " ".join(matching)

    def score(self, request: SentimentRequest) -> SentimentResult:
        text = self._tokenize_and_maybe_truncate(request.text, request.document_id)
        overall_score = self._run_pipeline(text)

        entity_scores: list[EntityScore] = []
        for ticker in TARGET_TICKERS:
            if ticker in text:
                snippet = self._sentences_containing(text, ticker)
                if snippet:
                    entity_score = self._run_pipeline(snippet)
                    entity_scores.append(EntityScore(ticker=ticker, score=entity_score))

        return SentimentResult(
            document_id=request.document_id,
            document_type=request.document_type,
            overall_score=overall_score,
            entity_scores=entity_scores,
            model_version=self.model_version,
            scored_at=int(time.time() * 1000),
        )
