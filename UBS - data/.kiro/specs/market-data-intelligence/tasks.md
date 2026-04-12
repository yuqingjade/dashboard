# Implementation Plan: market-data-intelligence

## Overview

Incremental build of the six-component pipeline in Python: Collector → Normaliser → Store → Scheduler → Sentiment_Analyser → Data Quality Monitor. Each task wires into the previous one; property-based tests use Hypothesis and target the 23 correctness properties from the design.

## Tasks

- [x] 1. Project scaffold and shared types
  - Create package layout: `collector/`, `normaliser/`, `sentiment/`, `store/`, `scheduler/`, `dq_monitor/`, `tests/`
  - Define Python dataclasses / Pydantic models for `OHLCVRecord`, `FilingRecord`, `NewsRecord`, `CollectorJob`, `CollectorResult`, `CollectorError`, `SentimentRequest`, `SentimentResult`, `EntityScore`, `CompletenessMetric`, `PriceAnomaly`
  - Add `pyproject.toml` with dependencies: `pydantic`, `hypothesis`, `pytest`, `sqlalchemy`, `psycopg2-binary`, `httpx`, `apscheduler`, `transformers`
  - _Requirements: 1.2, 1.5, 2.4, 4.2, 4.3, 5.2, 6.2, 6.3, 7.1_

- [x] 2. Store layer — OHLCV and metadata tables
  - [x] 2.1 Implement SQLAlchemy models and Alembic migrations for `ohlcv`, `completeness_metrics`, `universe_membership`, `backfill_jobs` tables (schema from design)
    - Include millisecond-precision `ts BIGINT` primary key on `ohlcv`
    - _Requirements: 1.5, 2.5, 3.4, 7.1, 8.1_
  - [x] 2.2 Implement `Store.write_ohlcv()` with upsert-on-conflict (dedup key: exchange, ticker, ts, bar_type)
    - _Requirements: 2.4, 8.1_
  - [x] 2.3 Write property test for OHLCV deduplication (Property 5)
    - **Property 5: OHLCV deduplication**
    - **Validates: Requirements 2.4**
  - [x] 2.4 Implement `Store.query_ohlcv()` and `Store.query_universe()` with time-range filtering
    - _Requirements: 3.5, 8.2_
  - [x] 2.5 Write property test for universe query correctness (Property 9)
    - **Property 9: Universe query correctness**
    - **Validates: Requirements 3.5**
  - [x] 2.6 Write property test for millisecond timestamp round-trip (Property 20)
    - **Property 20: Millisecond timestamp round-trip**
    - **Validates: Requirements 8.1**

- [x] 3. Store layer — document store and raw payload store
  - [x] 3.1 Implement SQLAlchemy models / JSONB columns for `filings` and `news_articles` tables; implement `Store.write_filing()` and `Store.write_news()` with upsert-on-conflict dedup keys
    - _Requirements: 4.3, 4.4, 5.2, 5.5_
  - [x] 3.2 Write property test for filing deduplication idempotence (Property 11)
    - **Property 11: Filing deduplication idempotence**
    - **Validates: Requirements 4.4**
  - [x] 3.3 Implement raw payload store adapter (`RawPayloadStore.put()` / `RawPayloadStore.get()`) backed by local filesystem or S3; store `raw_payload_ref` on every record
    - _Requirements: 8.3_
  - [x] 3.4 Write property test for raw payload retention (Property 21)
    - **Property 21: Raw payload retention**
    - **Validates: Requirements 8.3**
  - [x] 3.5 Implement `Store.query_filings()` and `Store.query_news()` with ticker/source/date-range filters
    - _Requirements: 5.5_
  - [x] 3.6 Write property test for news query filter correctness (Property 13)
    - **Property 13: News query filter correctness**
    - **Validates: Requirements 5.5**
  - [x] 3.7 Implement `Store.export_csv()` and `Store.export_json()` for any query result set
    - _Requirements: 8.4_
  - [x] 3.8 Write property test for export format correctness (Property 22)
    - **Property 22: Export format correctness**
    - **Validates: Requirements 8.4**

- [x] 4. Checkpoint — store layer complete
  - Ensure all tests pass, ask the user if questions arise.

- [x] 5. Normaliser
  - [x] 5.1 Implement `Normaliser.normalise_ohlcv()`: map raw source dicts to `OHLCVRecord`, validate all required fields, attach `exchange` identifier, reject/log records with missing or invalid fields
    - _Requirements: 1.2, 1.5_
  - [x] 5.2 Write property test for normalisation completeness — OHLCV (Property 1, partial)
    - **Property 1: Normalisation completeness (OHLCV)**
    - **Validates: Requirements 1.2**
  - [x] 5.3 Write property test for exchange identifier on every OHLCV record (Property 3)
    - **Property 3: Exchange identifier persisted on every OHLCV record**
    - **Validates: Requirements 1.5**
  - [x] 5.4 Implement `Normaliser.normalise_filing()` and `Normaliser.normalise_news()`: map raw dicts to `FilingRecord` / `NewsRecord`, extract all required fields, attach `raw_payload_ref`
    - _Requirements: 4.2, 5.2_
  - [x] 5.5 Write property test for normalisation completeness — filings and news (Property 1, remainder)
    - **Property 1: Normalisation completeness (filings + news)**
    - **Validates: Requirements 5.2**
  - [x] 5.6 Write property test for filing record completeness (Property 10)
    - **Property 10: Filing record completeness**
    - **Validates: Requirements 4.2, 4.3**
  - [x] 5.7 Implement `Normaliser.compute_sector_index()`: market-cap-weighted average over Sector_Universe closing prices
    - _Requirements: 3.2_
  - [x] 5.8 Write property test for market-cap-weighted sector index correctness (Property 7)
    - **Property 7: Market-cap-weighted sector index correctness**
    - **Validates: Requirements 3.2**

- [x] 6. Collector
  - [x] 6.1 Implement base `CollectorClient` with `httpx` retry wrapper: max 3 retries, delays 1 s / 2 s / 4 s, structured `CollectorError` logging on each failure, mark record failed after exhaustion
    - _Requirements: 1.3_
  - [x] 6.2 Write property test for collector retry and failure logging (Property 2)
    - **Property 2: Collector retry and failure logging**
    - **Validates: Requirements 1.3**
  - [x] 6.3 Implement authentication-error handler: on HTTP 401/403 log (source, timestamp), raise operator alert, make zero retry attempts
    - _Requirements: 5.4_
  - [x] 6.4 Write property test for news authentication error handling (Property 12)
    - **Property 12: News authentication error handling**
    - **Validates: Requirements 5.4**
  - [x] 6.5 Implement `HKEXMarketCollector` and `SSEMarketCollector` for real-time OHLCV; pipe raw payloads to `RawPayloadStore` then to `Normaliser`
    - _Requirements: 1.1, 1.2, 1.3_
  - [x] 6.6 Implement `BackfillCollector`: iterate date range, call source API, log gaps when source returns no data, write `backfill_jobs` log on completion
    - _Requirements: 2.1, 2.2, 2.3, 2.5_
  - [x] 6.7 Write property test for backfill gap logging (Property 4)
    - **Property 4: Backfill gap logging**
    - **Validates: Requirements 2.3**
  - [x]* 6.8 Write property test for backfill job log completeness (Property 6)
    - **Property 6: Backfill job log completeness**
    - **Validates: Requirements 2.5**
  - [x] 6.9 Implement `HKEXFilingCollector`: poll HKEX disclosure platform, deduplicate on (source_url, publication_ts), log dedup events, support 7-day lookback sweep
    - _Requirements: 4.1, 4.4, 4.5_
  - [x] 6.10 Implement `NewsCollector`: Bloomberg adapter + ≥2 configurable source adapters; extract headline, publication_ts, author, body_text, ticker_tags; support historical backfill up to source max lookback
    - _Requirements: 5.1, 5.2, 5.3, 5.6_
  - [x] 6.11 Implement `UniverseCollector`: daily OHLCV for Sector_Universe and Market_Universe constituents; record universe membership changes with effective dates
    - _Requirements: 3.1, 3.3, 3.4_
  - [x]* 6.12 Write property test for universe membership change recording (Property 8)
    - **Property 8: Universe membership change recording**
    - **Validates: Requirements 3.4**

- [x] 7. Checkpoint — collector and normaliser complete
  - Ensure all tests pass, ask the user if questions arise.

- [x] 8. Scheduler
  - [x] 8.1 Implement `Scheduler` using APScheduler: register all seven job types from the design schedule table (ohlcv_realtime every 60 s during open sessions, ohlcv_sector_daily at market close, filing_realtime every 5 min, filing_daily_sweep daily 02:00 UTC, news_market_hours every 15 min, news_off_hours every 60 min, dq_daily 06:00 UTC)
    - _Requirements: 1.1, 1.4, 3.3, 4.1, 5.3_
  - [x] 8.2 Implement market-session calendar helper (HKEX and SSE open/close times) used by Scheduler to gate real-time jobs
    - _Requirements: 1.4, 5.3_
  - [x]* 8.3 Write unit tests for Scheduler job registration and market-session gating using mocked clock
    - Test that ohlcv_realtime fires at ≤60 s intervals during open sessions
    - Test that news collection respects market-hours vs off-hours intervals
    - _Requirements: 1.1, 1.4, 5.3_

- [x] 9. Sentiment Analyser
  - [x] 9.1 Implement `SentimentAnalyser.score()`: load FinBERT (or compatible model), produce `overall_score` in [-1.0, 1.0], extract entity scores for each Target_Equity ticker found in text, clamp out-of-range outputs, log truncation when text exceeds model context
    - _Requirements: 6.1, 6.2, 6.3_
  - [x]* 9.2 Write property test for sentiment score range and entity completeness (Property 14)
    - **Property 14: Sentiment score range and entity completeness**
    - **Validates: Requirements 6.2, 6.3**
  - [x] 9.3 Implement event-driven consumer: subscribe to "document written" events from Store, call `SentimentAnalyser.score()`, write `SentimentResult` back to the document record within 60 s SLA
    - _Requirements: 6.1, 6.5_
  - [x] 9.4 Implement re-score job: on model version upgrade, iterate all stored documents, write new `SentimentResult` records preserving old records, tag each with `model_version`
    - _Requirements: 6.4, 6.5_
  - [x]* 9.5 Write property test for sentiment model version retention on re-score (Property 15)
    - **Property 15: Sentiment model version retention on re-score**
    - **Validates: Requirements 6.4, 6.5**

- [x] 10. Data Quality Monitor
  - [x] 10.1 Implement `DQMonitor.compute_completeness()`: for each (source, instrument, date) calculate `received / expected`, write to `completeness_metrics` table
    - _Requirements: 7.1_
  - [x]* 10.2 Write property test for completeness metric computation (Property 16)
    - **Property 16: Completeness metric computation**
    - **Validates: Requirements 7.1**
  - [x] 10.3 Implement alert emission: when ratio < 0.95 emit structured alert containing instrument, source, date, ratio to configurable alerting channel
    - _Requirements: 7.2_
  - [x]* 10.4 Write property test for low-completeness alert content (Property 17)
    - **Property 17: Low-completeness alert content**
    - **Validates: Requirements 7.2**
  - [x] 10.5 Implement `DQMonitor.detect_anomalies()`: scan OHLCV records, flag any single-period close-to-close change > 20%, write `PriceAnomaly` record, require minimum 2 prior periods before running detection
    - _Requirements: 7.3, 7.4_
  - [x]* 10.6 Write property test for price anomaly detection (Property 18)
    - **Property 18: Price anomaly detection**
    - **Validates: Requirements 7.3**
  - [x]* 10.7 Write property test for flagged anomaly records not auto-deleted (Property 19)
    - **Property 19: Flagged anomaly records are not auto-deleted**
    - **Validates: Requirements 7.4**
  - [x] 10.8 Implement `GET /health` endpoint (FastAPI or Flask): return `last_success_ts` per source per instrument, set status `"degraded"` if any source has no successful collection in the last 2× its scheduled interval
    - _Requirements: 7.5_
  - [x] 10.9 Implement data retention archival job: move records older than configured threshold to cold storage path, never delete; verify record remains retrievable via cold storage path
    - _Requirements: 8.5_
  - [x]* 10.10 Write property test for archival instead of deletion (Property 23)
    - **Property 23: Archival instead of deletion**
    - **Validates: Requirements 8.5**

- [x] 11. Checkpoint — enrichment and monitoring complete
  - Ensure all tests pass, ask the user if questions arise.

- [x] 12. Integration wiring
  - [x] 12.1 Wire Scheduler → Collector → Normaliser → Store pipeline: confirm each job type triggers the correct collector, normaliser, and store write path end-to-end using mocked external APIs
    - _Requirements: 1.1, 1.2, 1.4, 2.1, 3.1, 4.1, 5.1_
  - [x] 12.2 Wire Store "document written" event → Sentiment_Analyser → Store sentiment write path; confirm sentiment is attached to filing and news records
    - _Requirements: 6.1_
  - [x] 12.3 Wire DQMonitor into the daily `dq_daily` Scheduler job; confirm completeness metrics and anomaly flags are written after each daily run
    - _Requirements: 7.1, 7.2, 7.3_
  - [x] 12.4 Write integration tests for end-to-end OHLCV collection, normalisation, and storage (mocked HKEX/SSE APIs)
    - _Requirements: 1.1, 1.2, 1.4, 2.1, 2.2_
  - [x]* 12.5 Write integration tests for filing collection, deduplication, and sentiment scoring (mocked HKEX disclosure platform and sentiment model)
    - _Requirements: 4.1, 4.4, 6.1_
  - [ ]* 12.6 Write integration tests for news collection, backfill, and sentiment scoring (mocked news APIs)
    - _Requirements: 5.1, 5.3, 5.6, 6.1_

- [x] 13. Final checkpoint — all tests pass
  - Ensure all 23 property tests and all integration tests pass, ask the user if questions arise.

## Notes

- Tasks marked with `*` are optional and can be skipped for a faster MVP
- Property tests use Hypothesis with a minimum of 100 iterations per property; each test is tagged `# Feature: market-data-intelligence, Property N: <title>`
- All 23 correctness properties from the design are covered by sub-tasks 2.3, 2.5, 2.6, 3.2, 3.4, 3.6, 3.8, 5.2, 5.3, 5.5, 5.6, 5.8, 6.2, 6.4, 6.7, 6.8, 6.12, 9.2, 9.5, 10.2, 10.4, 10.6, 10.7, 10.10
- External APIs (HKEX, SSE, Bloomberg, news sources) are always mocked in tests
- Each task assumes all prior context documents (requirements.md, design.md) are available during implementation
