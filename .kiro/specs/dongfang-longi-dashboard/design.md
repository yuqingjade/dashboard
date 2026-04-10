# Design Document: Dongfang / LONGi Pair Trade Dashboard

## Overview

The dashboard is a Python-based analytical system that ingests financial news and market data for Dongfang Electric (1072.HK, long leg) and LONGi Green Energy (601012.SH, short leg), applies NLP-based analysis, and renders interactive multi-panel charts to support pair trade decision-making.

The system is structured as a pipeline of loosely coupled components: data ingestion (news + price + macro), NLP processing (clustering + sentiment), and rendering (Plotly charts). It can be deployed as a Jupyter notebook or a Dash/Streamlit web application.

---

## Architecture

```mermaid
flowchart TD
    subgraph Ingestion
        NS[News_Scraper]
        PF[Price_Feed]
        MF[Macro_Feed]
    end

    subgraph Storage
        AS[(Article_Store\nSQLite / Parquet)]
        PS[(Price_Store\nParquet)]
        MS[(Macro_Store\nParquet)]
    end

    subgraph NLP_Pipeline
        CE[Clustering_Engine\nTheme classifier + TF-IDF]
        SS[Sentiment_Scorer\nFinBERT / LLM]
    end

    subgraph Rendering
        RA[Module A Renderer\nKeyword cloud + theme dist]
        RB[Module B Renderer\nSentiment time series]
        RC[Module C Renderer\nPrice + macro overlay]
    end

    subgraph Dashboard
        DASH[Dash / Streamlit App\nor Jupyter Notebook]
    end

    NS --> AS
    PF --> PS
    MF --> MS
    AS --> CE
    AS --> SS
    CE --> RA
    SS --> RB
    PS --> RB
    PS --> RC
    MS --> RC
    RA --> DASH
    RB --> DASH
    RC --> DASH
```

The scheduler (APScheduler or a simple cron-like loop) triggers the full pipeline on a configurable interval (default 60 min). Each component is independently restartable; failures are isolated and surfaced as module-level error banners.

---

## Components and Interfaces

### News_Scraper

Fetches headlines and article snippets from Reuters, Bloomberg, Caixin, and 财联社.

```python
class NewsScraper:
    def fetch(self, ticker: str, lookback_days: int = 180) -> list[Article]: ...
    def run_all(self) -> ScraperResult: ...
```

- Uses `httpx` or `requests` with per-source adapters.
- Deduplication: SHA-256 hash of `(ticker, url)` as primary key; secondary check on `(ticker, headline, date)` within 24 h.
- On source failure: logs `{source, timestamp, http_status}` and continues.
- SLA: full refresh for both tickers ≤ 10 minutes.

### Article_Store

Persistent storage for raw and processed articles.

```python
class ArticleStore:
    def upsert(self, articles: list[Article]) -> int: ...          # returns inserted count
    def query(self, ticker: str, since: datetime) -> list[Article]: ...
    def purge_old(self, retention_days: int = 180) -> int: ...
```

- Backend: SQLite (development) or PostgreSQL (production). Schema defined below.
- Retention enforced by a nightly purge job.

### Clustering_Engine

Assigns each article to exactly one Theme and extracts top-10 keywords per Theme per ticker.

```python
class ClusteringEngine:
    def classify(self, articles: list[Article]) -> list[Article]:  # sets article.theme
    def extract_keywords(self, articles: list[Article]) -> dict[str, dict[str, list[str]]]:
        # returns {ticker: {theme: [kw1, kw2, ...]}}
```

- Strategy: LLM zero-shot classification (Claude / OpenAI) as primary; sentence-embedding cosine similarity as fallback.
- Keyword extraction: TF-IDF over per-theme corpus; LLM extraction as alternative.
- Insufficient data guard: if `count(articles, ticker, theme) < 5` → label theme as `"Insufficient Data"`.

### Sentiment_Scorer

Assigns a `Sentiment_Score ∈ [–1.0, +1.0]` to each article and aggregates to weekly means.

```python
class SentimentScorer:
    def score_article(self, article: Article) -> float: ...
    def aggregate_weekly(self, articles: list[Article]) -> pd.DataFrame:
        # columns: week_start, ticker, mean_sentiment
```

- FinBERT mapping: `positive → +confidence`, `negative → –confidence`, `neutral → 0.0`.
- Weekly aggregation: recency-weighted mean within each ISO week.
- On failure: logs `{article_id, error}` and excludes from aggregation.

### Price_Feed

Fetches daily OHLCV data for both tickers.

```python
class PriceFeed:
    def fetch(self, ticker: str, lookback_days: int = 180) -> pd.DataFrame:
        # columns: date, open, high, low, close, volume, imputed (bool)
```

- 1072.HK: `yfinance` (Yahoo Finance).
- 601012.SH: `akshare` or `tushare` for A-share data.
- Missing values: forward-fill close; set `imputed=True` for filled rows.

### Macro_Feed

Fetches macro indicator time series.

```python
class MacroFeed:
    def fetch_electricity_growth(self) -> pd.DataFrame: ...   # monthly YoY %
    def fetch_uhv_investment(self) -> pd.DataFrame: ...       # quarterly CNY bn
    def fetch_solar_asp(self) -> pd.DataFrame: ...            # monthly USD/W
```

- Sources: NBS API, NDRC announcements, PVInsights / OPIS.
- On unavailability: returns cached values and sets `stale=True` with `last_fetch_date`.

### Renderer

Produces Plotly figures for all three modules.

```python
class Renderer:
    def module_a(self, keywords: dict, theme_dist: dict) -> list[go.Figure]: ...
    def module_b(self, sentiment_df: pd.DataFrame, price_df: pd.DataFrame,
                 events: list[Event]) -> list[go.Figure]: ...
    def module_c(self, price_df: pd.DataFrame, macro_dfs: dict) -> list[go.Figure]: ...
```

- All charts use Plotly; `matplotlib` fallback for static export via `fig.write_image()`.
- Tooltips: Plotly's built-in `hovertemplate` with `date | value | series`.

### Dashboard

Composes all modules into a single page.

```python
class Dashboard:
    def build(self) -> dash.Dash | st.delta_generator.DeltaGenerator: ...
    def refresh(self) -> RefreshResult: ...
```

- Refresh schedule: APScheduler `IntervalTrigger(minutes=60)` (configurable).
- Manual refresh: button triggers `refresh()` coroutine; SLA ≤ 15 minutes.
- Module failure: catches exceptions per module, shows cached output + error banner.

---

## Data Models

### Article

```python
@dataclass
class Article:
    id: str                    # SHA-256(ticker + url)
    ticker: str                # "1072.HK" | "601012.SH"
    source: str                # "Reuters" | "Bloomberg" | "Caixin" | "财联社"
    headline: str
    body_snippet: str
    published_at: datetime     # UTC
    url: str
    theme: str | None          # assigned by ClusteringEngine
    sentiment_score: float | None  # assigned by SentimentScorer
```

### Article_Store Schema (SQLite)

```sql
CREATE TABLE articles (
    id              TEXT PRIMARY KEY,
    ticker          TEXT NOT NULL,
    source          TEXT NOT NULL,
    headline        TEXT NOT NULL,
    body_snippet    TEXT,
    published_at    TEXT NOT NULL,   -- ISO-8601 UTC
    url             TEXT NOT NULL,
    theme           TEXT,
    sentiment_score REAL,
    created_at      TEXT NOT NULL
);
CREATE INDEX idx_articles_ticker_date ON articles(ticker, published_at);
```

### PriceRow

```python
@dataclass
class PriceRow:
    date: date
    ticker: str
    open: float
    high: float
    low: float
    close: float
    volume: int
    imputed: bool
```

### MacroSeries

```python
@dataclass
class MacroSeries:
    indicator: str        # "electricity_growth" | "uhv_investment" | "solar_asp"
    period: date          # month-start or quarter-start
    value: float
    unit: str             # "%" | "CNY_bn" | "USD/W"
    stale: bool
    last_fetch_date: datetime
```

### Event (for chart annotations)

```python
@dataclass
class Event:
    date: date
    label: str            # e.g. "Earnings Release", "Policy Announcement"
    ticker: str
```

### WeeklySentiment

```python
@dataclass
class WeeklySentiment:
    week_start: date
    ticker: str
    mean_sentiment: float
    article_count: int
```

### CorrelationResult

```python
@dataclass
class CorrelationResult:
    ticker: str
    lag_weeks: int        # 0, 1, or 2
    pearson_r: float
```

---

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system — essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Property 1: Deduplication preserves earliest record

*For any* collection of articles where two or more share the same URL (or the same headline for the same ticker within 24 hours), after ingestion into the Article_Store exactly one record per duplicate group SHALL remain, and it SHALL be the one with the earliest `published_at` timestamp.

**Validates: Requirements 1.3**

---

### Property 2: Sentiment score range invariant

*For any* article processed by the Sentiment_Scorer, the resulting `sentiment_score` SHALL lie in the closed interval [–1.0, +1.0].

**Validates: Requirements 3.1, 3.2**

---

### Property 3: Weekly sentiment aggregation recency weighting

*For any* set of articles within the same ISO week and ticker, the weekly mean sentiment computed by `aggregate_weekly` SHALL equal the recency-weighted mean of the individual article scores, where more recent articles receive strictly higher weight than earlier articles in the same week.

**Validates: Requirements 3.3**

---

### Property 4: Indexed price normalization

*For any* price series for a given ticker, the `Indexed_Price` value on the first trading day of the 6-month window SHALL equal exactly 100, and all subsequent values SHALL be proportionally scaled relative to that base.

**Validates: Requirements 5.1**

---

### Property 5: Theme assignment completeness

*For any* article processed by the Clustering_Engine, the article SHALL be assigned to exactly one Theme from the set {Policy, Orders/Backlog, Earnings, Macro, Competition, Insufficient Data}, and no article SHALL have a null or unknown theme after processing.

**Validates: Requirements 2.1, 2.4**

---

### Property 6: Keyword extraction insufficient-data guard

*For any* (ticker, theme) pair where the article count is fewer than 5, the Clustering_Engine SHALL return `"Insufficient Data"` rather than a keyword list, and SHALL NOT return a non-empty keyword list for that pair.

**Validates: Requirements 2.4**

---

### Property 7: Forward-fill imputation flag consistency

*For any* price series returned by the Price_Feed, every row where `close` was forward-filled from a prior day SHALL have `imputed=True`, and every row where `close` was sourced directly from the provider SHALL have `imputed=False`.

**Validates: Requirements 4.6**

---

### Property 8: Correlation lag correctness

*For any* weekly sentiment series and weekly price return series for a given ticker, the Pearson correlation computed at lag `k` (k ∈ {0, 1, 2}) SHALL equal the standard Pearson r between the sentiment series and the price return series shifted by `k` weeks.

**Validates: Requirements 3.6**

---

## Error Handling

| Failure Scenario | Component | Behavior |
|---|---|---|
| News source unreachable | News_Scraper | Log `{source, timestamp, http_status}`; continue with remaining sources |
| Duplicate article detected | News_Scraper / Article_Store | Discard duplicate; retain earliest record |
| Sentiment API / model failure | Sentiment_Scorer | Log `{article_id, error}`; exclude article from weekly aggregation |
| Price provider missing values | Price_Feed | Forward-fill close; set `imputed=True` |
| Macro source unavailable | Macro_Feed | Use cached values; set `stale=True`; display staleness warning with `last_fetch_date` |
| Module refresh failure | Dashboard | Show cached output; display error banner with module name and failure reason |
| Insufficient articles for theme | Clustering_Engine | Label theme as `"Insufficient Data"`; skip keyword extraction |

All errors are logged with structured fields (timestamp, component, severity, message) using Python's `logging` module with a JSON formatter for machine-parseable output.

---

## Testing Strategy

### Unit Tests (pytest)

Focus on specific examples, edge cases, and error conditions:

- `test_deduplication`: verify that inserting duplicate articles retains only the earliest record
- `test_sentiment_score_bounds`: verify FinBERT label mapping produces scores in [–1, +1]
- `test_indexed_price_base`: verify first-day indexed price equals 100
- `test_insufficient_data_guard`: verify keyword extraction returns `"Insufficient Data"` when article count < 5
- `test_forward_fill_flag`: verify `imputed=True` is set correctly on filled rows
- `test_macro_staleness_warning`: verify stale flag and last_fetch_date are set when source is unavailable
- `test_correlation_lag`: verify Pearson r at lag k matches manual calculation

### Property-Based Tests (Hypothesis)

Each property test runs a minimum of 100 iterations. Tests are tagged with the corresponding design property.

**Library**: `hypothesis` (Python)

```
# Feature: dongfang-longi-dashboard, Property 1: Deduplication preserves earliest record
# Feature: dongfang-longi-dashboard, Property 2: Sentiment score range invariant
# Feature: dongfang-longi-dashboard, Property 3: Weekly sentiment aggregation recency weighting
# Feature: dongfang-longi-dashboard, Property 4: Indexed price normalization
# Feature: dongfang-longi-dashboard, Property 5: Theme assignment completeness
# Feature: dongfang-longi-dashboard, Property 6: Keyword extraction insufficient-data guard
# Feature: dongfang-longi-dashboard, Property 7: Forward-fill imputation flag consistency
# Feature: dongfang-longi-dashboard, Property 8: Correlation lag correctness
```

Property tests generate:
- Random collections of `Article` objects with varying URLs, headlines, tickers, and timestamps (Properties 1, 5, 6)
- Random article batches with random sentiment scores and timestamps within a week (Property 3)
- Random price series with random missing-value patterns (Properties 4, 7)
- Random weekly sentiment and price return series (Property 8)

### Integration Tests

- End-to-end pipeline smoke test with mocked HTTP responses (verifies component wiring)
- Dashboard render test: verify all three modules produce non-empty Plotly figures
- Refresh cycle test: verify full refresh completes within the 15-minute SLA using a mock data source

### Test Configuration

- `pytest` with `hypothesis` settings: `max_examples=100`, `deriving=True`
- CI: run unit + property tests on every PR; integration tests on merge to main
- Coverage target: ≥ 80% line coverage on NLP pipeline and data model modules
