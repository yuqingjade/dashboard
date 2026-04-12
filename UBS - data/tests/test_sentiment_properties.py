"""Property-based tests for sentiment analyser.

# Feature: market-data-intelligence, Property 14: Sentiment score range and entity completeness
# Validates: Requirements 6.2, 6.3

# Feature: market-data-intelligence, Property 15: Sentiment model version retention on re-score
# Validates: Requirements 6.4, 6.5
"""

from __future__ import annotations

import uuid
from unittest.mock import MagicMock

from hypothesis import given, settings
from hypothesis import strategies as st

from models import SentimentRequest
from sentiment.analyser import SentimentAnalyser, TARGET_TICKERS

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_TICKER_HK = "1072.HK"
_TICKER_SH = "601012.SH"

# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------

# Raw scores the mock model can return — includes out-of-range values to
# exercise the clamping logic.
raw_score_strategy = st.floats(
    min_value=-5.0,
    max_value=5.0,
    allow_nan=False,
    allow_infinity=False,
)

# Labels the mock model can return.
label_strategy = st.sampled_from(["positive", "negative", "neutral"])

# Arbitrary text fragments that do NOT contain either target ticker.
plain_text_strategy = st.text(
    alphabet=st.characters(
        blacklist_characters="".join(TARGET_TICKERS),
        blacklist_categories=("Cs",),
    ),
    min_size=1,
    max_size=200,
).filter(lambda t: _TICKER_HK not in t and _TICKER_SH not in t)

# Which tickers (if any) to embed in the generated text.
ticker_inclusion_strategy = st.frozensets(
    st.sampled_from(TARGET_TICKERS), max_size=len(TARGET_TICKERS)
)


@st.composite
def sentiment_scenario(draw):
    """Generate a (SentimentRequest, mock_label, mock_raw_score) triple.

    The text may or may not contain target ticker mentions.  The mock pipeline
    always returns the same (label, raw_score) pair for every call so we can
    reason about clamping deterministically.
    """
    base_text = draw(plain_text_strategy)
    tickers_in_text = draw(ticker_inclusion_strategy)

    # Embed tickers into the text so the analyser can detect them.
    text = base_text
    for ticker in tickers_in_text:
        text = text + f" {ticker} reported results."

    label = draw(label_strategy)
    raw_score = draw(raw_score_strategy)

    doc_type = draw(st.sampled_from(["filing", "news"]))

    request = SentimentRequest(
        document_id=str(uuid.uuid4()),
        document_type=doc_type,
        text=text,
        model_version="finbert-v1",
    )

    return {
        "request": request,
        "tickers_in_text": tickers_in_text,
        "label": label,
        "raw_score": raw_score,
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_mock_pipeline(label: str, raw_score: float) -> MagicMock:
    """Return a mock HuggingFace pipeline that always yields (label, raw_score)."""
    mock_tokenizer = MagicMock()
    # One token per whitespace-separated word — keeps truncation logic simple.
    mock_tokenizer.encode.side_effect = (
        lambda text, **kwargs: list(range(len(text.split())))
    )
    mock_tokenizer.decode.side_effect = (
        lambda tokens, **kwargs: " ".join(str(t) for t in tokens)
    )

    mock_pipe = MagicMock()
    mock_pipe.tokenizer = mock_tokenizer
    mock_pipe.return_value = [{"label": label, "score": raw_score}]
    return mock_pipe


# ---------------------------------------------------------------------------
# Property 14: Sentiment score range and entity completeness
# ---------------------------------------------------------------------------

@given(scenario=sentiment_scenario())
@settings(max_examples=100)
def test_property14_overall_score_in_range(scenario):
    """Property 14 (overall score): For any text document processed by the
    Sentiment_Analyser, the overall_score SHALL be in the range [-1.0, 1.0].

    # Feature: market-data-intelligence, Property 14: Sentiment score range and entity completeness
    # Validates: Requirements 6.2
    """
    request: SentimentRequest = scenario["request"]
    label: str = scenario["label"]
    raw_score: float = scenario["raw_score"]

    pipe = _make_mock_pipeline(label, raw_score)
    analyser = SentimentAnalyser(pipeline=pipe)

    result = analyser.score(request)

    assert -1.0 <= result.overall_score <= 1.0, (
        f"overall_score {result.overall_score!r} is outside [-1.0, 1.0] "
        f"(label={label!r}, raw_score={raw_score!r})"
    )


@given(scenario=sentiment_scenario())
@settings(max_examples=100)
def test_property14_entity_scores_in_range(scenario):
    """Property 14 (entity scores): For each Target_Equity ticker mentioned in
    the text, the entity_scores array SHALL contain an entry for that ticker
    with a score in [-1.0, 1.0].

    # Feature: market-data-intelligence, Property 14: Sentiment score range and entity completeness
    # Validates: Requirements 6.3
    """
    request: SentimentRequest = scenario["request"]
    tickers_in_text: frozenset[str] = scenario["tickers_in_text"]
    label: str = scenario["label"]
    raw_score: float = scenario["raw_score"]

    pipe = _make_mock_pipeline(label, raw_score)
    analyser = SentimentAnalyser(pipeline=pipe)

    result = analyser.score(request)

    entity_map = {e.ticker: e.score for e in result.entity_scores}

    for ticker in tickers_in_text:
        # The analyser must produce an entry for every ticker present in the text.
        assert ticker in entity_map, (
            f"entity_scores missing entry for ticker {ticker!r} "
            f"which appears in the text.\n"
            f"  text={request.text!r}\n"
            f"  entity_scores={result.entity_scores!r}"
        )
        score = entity_map[ticker]
        assert -1.0 <= score <= 1.0, (
            f"entity score for {ticker!r} is {score!r}, outside [-1.0, 1.0] "
            f"(label={label!r}, raw_score={raw_score!r})"
        )


@given(scenario=sentiment_scenario())
@settings(max_examples=100)
def test_property14_no_spurious_entity_scores(scenario):
    """Property 14 (no spurious entries): entity_scores SHALL NOT contain
    entries for tickers that are not mentioned in the text.

    # Feature: market-data-intelligence, Property 14: Sentiment score range and entity completeness
    # Validates: Requirements 6.3
    """
    request: SentimentRequest = scenario["request"]
    tickers_in_text: frozenset[str] = scenario["tickers_in_text"]
    label: str = scenario["label"]
    raw_score: float = scenario["raw_score"]

    pipe = _make_mock_pipeline(label, raw_score)
    analyser = SentimentAnalyser(pipeline=pipe)

    result = analyser.score(request)

    for entry in result.entity_scores:
        assert entry.ticker in tickers_in_text, (
            f"entity_scores contains spurious entry for {entry.ticker!r} "
            f"which is NOT in the text.\n"
            f"  text={request.text!r}\n"
            f"  tickers_in_text={set(tickers_in_text)!r}"
        )


# ---------------------------------------------------------------------------
# Property 15: Sentiment model version retention on re-score
# ---------------------------------------------------------------------------

import uuid as _uuid_mod

from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from models import SentimentResult
from sentiment.consumer import SentimentConsumer
from sentiment.rescore import RescoreJob
from store.database import Base
from store.db_models import FilingRow, NewsArticleRow


def _make_in_memory_engine():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    return engine


def _make_mock_analyser_for_version(model_version: str) -> MagicMock:
    """Return a mock analyser whose score() returns a SentimentResult tagged with model_version."""
    analyser = MagicMock()
    analyser.model_version = model_version

    def score(request):
        return SentimentResult(
            document_id=request.document_id,
            document_type=request.document_type,
            overall_score=0.1,
            entity_scores=[],
            model_version=analyser.model_version,
            scored_at=1_700_000_000_000,
        )

    analyser.score.side_effect = score
    return analyser


# Strategies for Property 15
_doc_id_strategy = st.text(
    alphabet=st.characters(whitelist_categories=("Lu", "Ll", "Nd"), whitelist_characters="-_"),
    min_size=1,
    max_size=36,
)

_doc_type_strategy = st.sampled_from(["filing", "news"])

# Model version strings: non-empty, distinct pair guaranteed by filter
_model_version_strategy = st.text(
    alphabet=st.characters(whitelist_categories=("Lu", "Ll", "Nd"), whitelist_characters=".-_"),
    min_size=1,
    max_size=32,
)


@st.composite
def rescore_scenario(draw):
    """Generate (document_id, document_type, v1, v2) where v1 != v2."""
    doc_id = str(_uuid_mod.uuid4())
    doc_type = draw(_doc_type_strategy)
    v1 = draw(_model_version_strategy)
    v2 = draw(_model_version_strategy.filter(lambda v: v != v1))
    return {"doc_id": doc_id, "doc_type": doc_type, "v1": v1, "v2": v2}


@given(scenario=rescore_scenario())
@settings(max_examples=100)
def test_property15_both_versions_retained_after_rescore(scenario):
    """Property 15: For any document scored under V1, after a re-score under V2,
    the Store SHALL contain both the V1 SentimentResult and the V2 SentimentResult,
    each carrying its respective model_version identifier.

    # Feature: market-data-intelligence, Property 15: Sentiment model version retention on re-score
    # Validates: Requirements 6.4, 6.5
    """
    doc_id: str = scenario["doc_id"]
    doc_type: str = scenario["doc_type"]
    v1: str = scenario["v1"]
    v2: str = scenario["v2"]

    engine = _make_in_memory_engine()

    # Insert the document row
    with Session(engine) as session:
        if doc_type == "filing":
            row = FilingRow(
                filing_id=doc_id,
                source_url=f"http://example.com/{doc_id}",
                publication_ts=1_700_000_000_000,
                stock_code="1072.HK",
                filing_type="annual",
                title="Test Filing",
                full_text="Some financial text.",
                sentiment=[],
            )
        else:
            row = NewsArticleRow(
                article_id=doc_id,
                source_name="bloomberg",
                headline=f"Headline {doc_id}",
                publication_ts=1_700_000_000_000,
                body_text="Some news body.",
                ticker_tags=["1072.HK"],
                sentiment=[],
            )
        session.add(row)
        session.commit()

    # Score under V1
    analyser_v1 = _make_mock_analyser_for_version(v1)
    consumer_v1 = SentimentConsumer(analyser_v1, engine)
    consumer_v1.process(doc_id, doc_type)

    # Re-score under V2 via RescoreJob
    analyser_v2 = _make_mock_analyser_for_version(v1)  # start with v1, job will update
    consumer_v2 = SentimentConsumer(analyser_v2, engine)
    job = RescoreJob(consumer_v2, engine)
    job.run(v2)

    # Verify both versions are present in the store
    with Session(engine) as session:
        if doc_type == "filing":
            stored_row = session.get(FilingRow, doc_id)
        else:
            stored_row = session.get(NewsArticleRow, doc_id)

        assert stored_row is not None
        sentiment_records = stored_row.sentiment or []

        versions_stored = [r["model_version"] for r in sentiment_records]

        assert v1 in versions_stored, (
            f"V1 SentimentResult (model_version={v1!r}) missing after re-score. "
            f"Found versions: {versions_stored!r}"
        )
        assert v2 in versions_stored, (
            f"V2 SentimentResult (model_version={v2!r}) missing after re-score. "
            f"Found versions: {versions_stored!r}"
        )

        # Each record must carry its own correct model_version identifier
        v1_records = [r for r in sentiment_records if r["model_version"] == v1]
        v2_records = [r for r in sentiment_records if r["model_version"] == v2]

        assert len(v1_records) >= 1, f"No record with model_version={v1!r}"
        assert len(v2_records) >= 1, f"No record with model_version={v2!r}"

        for r in v1_records:
            assert r["model_version"] == v1, (
                f"Record claims model_version={r['model_version']!r}, expected {v1!r}"
            )
        for r in v2_records:
            assert r["model_version"] == v2, (
                f"Record claims model_version={r['model_version']!r}, expected {v2!r}"
            )
