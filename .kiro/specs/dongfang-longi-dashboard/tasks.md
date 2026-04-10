# Implementation Plan: Dongfang / LONGi Pair Trade Dashboard

## Overview

Implement the dashboard as a Python pipeline: data ingestion (news + price + macro) → NLP processing (clustering + sentiment) → Plotly rendering → Dash/Streamlit app. Each task builds incrementally toward a fully wired, runnable dashboard.

## Tasks

- [x] 1. Set up project structure, data models, and storage layer
  - Create directory layout: `src/models/`, `src/ingestion/`, `src/nlp/`, `src/rendering/`, `src/dashboard/`, `tests/`
  - Implement `Article`, `PriceRow`, `MacroSeries`, `Event`, `WeeklySentiment`, `CorrelationResult` dataclasses in `src/models/models.py`
  - Implement `ArticleStore` with `upsert`, `query`, and `purge_old` methods backed by SQLite; apply the schema from the design (table + index)
  - Add `requirements.txt` with core dependencies: `httpx`, `pandas`, `yfinance`, `akshare`, `plotly`, `dash`, `finbert-embedding` or `transformers`, `hypothesis`, `pytest`, `apscheduler`
  - _Requirements: 1.2, 1.6_

  - [x]* 1.1 Write property test for deduplication (Property 1)
    - **Property 1: Deduplication preserves earliest record**
    - Generate random collections of `Article` objects with duplicate URLs and headlines; assert `ArticleStore.upsert` retains only the earliest `published_at` per duplicate group
    - **Validates: Requirements 1.3**

- [x] 2. Implement News_Scraper
  - Implement `NewsScraper` with per-source adapters for Reuters, Bloomberg, Caixin, and 财联社 using `httpx`
  - Implement deduplication logic: SHA-256 hash of `(ticker, url)` as primary key; secondary check on `(ticker, headline, date)` within 24 h
  - On source failure: log `{source, timestamp, http_status}` and continue; wire into `ArticleStore.upsert`
  - _Requirements: 1.1, 1.2, 1.3, 1.4, 1.5_

  - [ ]* 2.1 Write unit tests for News_Scraper
    - `test_deduplication`: insert duplicate articles, assert only earliest record retained
    - `test_source_failure_continues`: mock one source to return HTTP 500, assert remaining sources still fetched
    - _Requirements: 1.3, 1.4_

- [x] 3. Implement Price_Feed and Macro_Feed
  - Implement `PriceFeed.fetch` for 1072.HK via `yfinance` and 601012.SH via `akshare`; forward-fill missing close values and set `imputed=True`
  - Implement `MacroFeed` with `fetch_electricity_growth`, `fetch_uhv_investment`, `fetch_solar_asp`; on unavailability return cached values with `stale=True` and `last_fetch_date`
  - Persist price data to Parquet files in `data/prices/`; persist macro data to `data/macro/`
  - _Requirements: 4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 4.7_

  - [ ]* 3.1 Write property test for forward-fill imputation flag (Property 7)
    - **Property 7: Forward-fill imputation flag consistency**
    - Generate random price series with random missing-value patterns; assert every forward-filled row has `imputed=True` and every directly sourced row has `imputed=False`
    - **Validates: Requirements 4.6**

  - [ ]* 3.2 Write unit tests for Price_Feed and Macro_Feed
    - `test_forward_fill_flag`: verify `imputed=True` on filled rows
    - `test_macro_staleness_warning`: mock unavailable source, assert `stale=True` and `last_fetch_date` set
    - _Requirements: 4.6, 4.7_

- [x] 4. Checkpoint — Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [x] 5. Implement Clustering_Engine
  - Implement `ClusteringEngine.classify` using LLM zero-shot classification (OpenAI/Claude) as primary and sentence-embedding cosine similarity as fallback; assign exactly one Theme per article
  - Implement `ClusteringEngine.extract_keywords` using TF-IDF; return `"Insufficient Data"` for any `(ticker, theme)` pair with fewer than 5 articles
  - _Requirements: 2.1, 2.2, 2.3, 2.4_

  - [x] 5.1 Write property test for theme assignment completeness (Property 5)
    - **Property 5: Theme assignment completeness**
    - Generate random `Article` lists; assert every article after `classify` has a non-null theme from the allowed set `{Policy, Orders/Backlog, Earnings, Macro, Competition, Insufficient Data}`
    - **Validates: Requirements 2.1, 2.4**

  - [x] 5.2 Write property test for keyword extraction insufficient-data guard (Property 6)
    - **Property 6: Keyword extraction insufficient-data guard**
    - Generate random `(ticker, theme)` groups with article counts below 5; assert `extract_keywords` returns `"Insufficient Data"` and no keyword list for those groups
    - **Validates: Requirements 2.4**

  - [x] 5.3 Write unit tests for Clustering_Engine
    - `test_insufficient_data_guard`: verify `"Insufficient Data"` returned when article count < 5
    - `test_theme_assignment_exhaustive`: verify no article has null theme after processing
    - _Requirements: 2.1, 2.4_

- [x] 6. Implement Sentiment_Scorer
  - Implement `SentimentScorer.score_article` using FinBERT (via `transformers`); map `positive → +confidence`, `negative → –confidence`, `neutral → 0.0`
  - Implement `SentimentScorer.aggregate_weekly` computing recency-weighted mean per ISO week per ticker; log and exclude articles on scoring failure
  - Implement `CorrelationResult` computation: Pearson r at lags 0, 1, 2 weeks between weekly sentiment and weekly price returns
  - _Requirements: 3.1, 3.2, 3.3, 3.6, 3.7_

  - [x] 6.1 Write property test for sentiment score range invariant (Property 2)
    - **Property 2: Sentiment score range invariant**
    - Generate random article inputs; assert `score_article` always returns a value in `[-1.0, +1.0]`
    - **Validates: Requirements 3.1, 3.2**

  - [ ] 6.2 Write property test for weekly sentiment aggregation recency weighting (Property 3)
    - **Property 3: Weekly sentiment aggregation recency weighting**
    - Generate random article batches within the same ISO week; assert `aggregate_weekly` result equals the recency-weighted mean and that more recent articles receive strictly higher weight
    - **Validates: Requirements 3.3**

  - [x] 6.3 Write property test for correlation lag correctness (Property 8)
    - **Property 8: Correlation lag correctness**
    - Generate random weekly sentiment and price return series; assert Pearson r at lag `k` equals `scipy.stats.pearsonr` of sentiment vs price-returns shifted by `k` weeks
    - **Validates: Requirements 3.6**

  - [x] 6.4 Write unit tests for Sentiment_Scorer
    - `test_sentiment_score_bounds`: verify FinBERT label mapping produces scores in `[-1, +1]`
    - `test_correlation_lag`: verify Pearson r at lag k matches manual calculation
    - _Requirements: 3.1, 3.2, 3.6_

- [x] 7. Checkpoint — Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

- [x] 8. Implement Renderer (Module A — keyword cloud and theme distribution)
  - Implement `Renderer.module_a`: side-by-side keyword bar charts (top 10 per Theme per ticker) and theme distribution bar chart as Plotly figures
  - Wire `ClusteringEngine` output into `Renderer.module_a`
  - _Requirements: 2.5, 2.6_

- [x] 9. Implement Renderer (Module B — sentiment time series and correlation)
  - Implement `Renderer.module_b`: dual-line weekly sentiment chart with event annotation markers; add correlation table (lags 0/1/2) below the chart
  - Wire `SentimentScorer` and `PriceFeed` output into `Renderer.module_b`
  - _Requirements: 3.4, 3.5, 3.6_

- [x] 10. Implement Renderer (Module C — price, macro overlay, volume/momentum)
  - Implement `Renderer.module_c`:
    - Top panel: Indexed_Price for both tickers on primary y-axis; electricity growth YoY % on secondary y-axis
    - Middle panel: UHV investment bar chart aligned to same time axis
    - Lower panel: solar ASP line chart aligned to same time axis
    - Volume/momentum panel: 20-day rolling average volume and RSI(14) for both tickers
  - Add `hovertemplate` tooltips (`date | value | series`) to all traces
  - Add `matplotlib` static export fallback via `fig.write_image()`
  - _Requirements: 5.1, 5.2, 5.3, 5.4, 5.5, 5.6, 5.7, 5.8_

  - [x] 10.1 Write property test for indexed price normalization (Property 4)
    - **Property 4: Indexed price normalization**
    - Generate random price series; assert `Indexed_Price` on the first trading day equals exactly 100 and all subsequent values are proportionally scaled
    - **Validates: Requirements 5.1**

  - [x] 10.2 Write unit tests for Renderer
    - `test_indexed_price_base`: verify first-day indexed price equals 100
    - `test_module_c_panels`: verify `module_c` returns the expected number of non-empty Plotly figures
    - _Requirements: 5.1, 5.2_

- [x] 11. Implement Dashboard composition and refresh scheduler
  - Implement `Dashboard.build` composing all three module renderers into a single Dash or Streamlit page (scrollable or tabbed layout)
  - Implement `Dashboard.refresh` wiring `NewsScraper → ArticleStore → ClusteringEngine → SentimentScorer → PriceFeed → MacroFeed → Renderer`
  - Add APScheduler `IntervalTrigger(minutes=60)` (configurable); add manual refresh button
  - Display per-module last-updated timestamps; catch per-module exceptions and show cached output + error banner
  - Implement theme-drill-down: clicking a Theme shows article headlines for that ticker
  - _Requirements: 2.7, 6.1, 6.2, 6.3, 6.4, 6.5, 6.6_

  - [x] 11.1 Write integration tests for the full pipeline
    - End-to-end smoke test with mocked HTTP responses verifying component wiring
    - Dashboard render test: assert all three modules produce non-empty Plotly figures
    - Refresh cycle test: assert full refresh completes within 15-minute SLA using mock data source
    - _Requirements: 6.4, 6.5_

- [x] 12. Final checkpoint — Ensure all tests pass
  - Ensure all tests pass, ask the user if questions arise.

## Notes

- Tasks marked with `*` are optional and can be skipped for a faster MVP
- Each task references specific requirements for traceability
- Property tests use `hypothesis` with `max_examples=100`
- Checkpoints ensure incremental validation at each pipeline stage
