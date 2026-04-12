"""Tests for SentimentAnalyser.score() using a mock pipeline."""

import logging
import unittest
from unittest.mock import MagicMock

from models import SentimentRequest
from sentiment.analyser import SentimentAnalyser


def _make_pipeline(label: str, score: float) -> MagicMock:
    """Build a mock HuggingFace pipeline that always returns the given label/score."""
    mock_tokenizer = MagicMock()
    # encode returns a list of token ids; decode returns a string
    mock_tokenizer.encode.side_effect = lambda text, **kwargs: list(range(len(text.split())))
    mock_tokenizer.decode.side_effect = lambda tokens, **kwargs: " ".join(
        str(t) for t in tokens
    )

    mock_pipe = MagicMock()
    mock_pipe.tokenizer = mock_tokenizer
    mock_pipe.return_value = [{"label": label, "score": score}]
    return mock_pipe


def _make_request(text: str = "The company performed well.") -> SentimentRequest:
    return SentimentRequest(
        document_id="doc-001",
        document_type="news",
        text=text,
        model_version="finbert-v1",
    )


class TestSentimentAnalyser(unittest.TestCase):

    def test_score_positive_text(self):
        pipe = _make_pipeline("positive", 0.85)
        analyser = SentimentAnalyser(pipeline=pipe)
        result = analyser.score(_make_request("Earnings beat expectations."))
        self.assertGreater(result.overall_score, 0)

    def test_score_negative_text(self):
        pipe = _make_pipeline("negative", 0.90)
        analyser = SentimentAnalyser(pipeline=pipe)
        result = analyser.score(_make_request("Revenue missed forecasts badly."))
        self.assertLess(result.overall_score, 0)

    def test_score_clamps_out_of_range(self):
        pipe = _make_pipeline("positive", 1.5)
        analyser = SentimentAnalyser(pipeline=pipe)
        result = analyser.score(_make_request("Incredible growth."))
        self.assertLessEqual(result.overall_score, 1.0)
        self.assertAlmostEqual(result.overall_score, 1.0)

    def test_score_entity_found_in_text(self):
        pipe = _make_pipeline("positive", 0.75)
        analyser = SentimentAnalyser(pipeline=pipe)
        text = "1072.HK reported strong quarterly results today."
        result = analyser.score(_make_request(text))
        tickers = [e.ticker for e in result.entity_scores]
        self.assertIn("1072.HK", tickers)

    def test_score_entity_not_in_text(self):
        pipe = _make_pipeline("neutral", 0.60)
        analyser = SentimentAnalyser(pipeline=pipe)
        result = analyser.score(_make_request("Markets were flat today."))
        self.assertEqual(result.entity_scores, [])

    def test_score_truncates_long_text(self):
        # Build text whose word-count exceeds MAX_TOKENS (512)
        long_text = " ".join(["word"] * 600)

        # Make tokenizer return one token per word so we exceed 512
        mock_tokenizer = MagicMock()
        mock_tokenizer.encode.side_effect = lambda text, **kwargs: list(
            range(len(text.split()))
        )
        mock_tokenizer.decode.side_effect = lambda tokens, **kwargs: " ".join(
            ["word"] * len(tokens)
        )

        mock_pipe = MagicMock()
        mock_pipe.tokenizer = mock_tokenizer
        mock_pipe.return_value = [{"label": "neutral", "score": 0.5}]

        analyser = SentimentAnalyser(pipeline=mock_pipe)

        with self.assertLogs("sentiment.analyser", level="WARNING") as cm:
            analyser.score(_make_request(long_text))

        self.assertTrue(
            any("TRUNCATED" in line and "doc-001" in line for line in cm.output)
        )


if __name__ == "__main__":
    unittest.main()
