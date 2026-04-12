# Design Document: market-data-intelligence

## Overview

The market-data-intelligence system is a data-collection and enrichment pipeline that aggregates real-time and historical financial data for two target equities (Dongfang Electric 1072.HK, LONGi Green Energy 601012.SH), the energy-sector universe, and the broader market (HSI, SSE Composite). It ingests structured OHLCV price data from HKEX and SSE, unstructured text from HKEX regulatory filings and multi-source financial news (Bloomberg + ≥2 configurable sources), runs NLP-based sentiment analysis, and persists everything in a unified, queryable store.

The system is designed around six discrete components — Collector, Normaliser, Sentiment_Analyser, Store, Scheduler, and Data Quality Monitor — each with a well-defined interface. Components communicate through an internal event bus (async message queue) so that ingestion, normalisation, and enrichment pipelines are decoupled and independently scalable.

### Design Goals

- Sub-60-second latency for real-time OHLCV during open sessions
- Sub-5-minute latency for new HKEX filing ingestion
- Sentiment scoring within 60 seconds of document ingestion
- Millisecond-precision storage with raw payload retention
- Idempotent ingestion (safe to re-run without duplicates)
- Observable: health-check endpoint, completeness metrics, anomaly flags

---

## Architecture

```mermaid
graph TD
    subgraph External Sources
        HKEX_MKT[HKEX Market Data API]
        SSE_MKT[SSE Market Data API]
        HKEX_NEWS[HKEX Disclosure Platform]
        BLOOMBERG[Bloomberg API]
        NEWS_API[Other News APIs ≥2]
    end

    subgraph Scheduler
        SCHED[Scheduler\nCron + Event Triggers]
    end

    subgraph Ingestion
        COL[Collector]
        NORM[Normaliser]
    end

    subgraph Enrichment
        SA[Sentiment_Analyser]
    end

    subgraph Storage
        TS_DB[(Time-Series DB\nOHLCV + Metrics)]
        DOC_DB[(Document Store\nFilings + News)]
        RAW[(Raw Payload Store)]
    end

    subgraph Monitoring
        DQM[Data Quality Monitor]
        HEALTH[Health-Check Endpoint]
    end

    SCHED -->|trigger jobs| COL
    COL --> HKEX_MKT
    COL --> SSE_MKT
    COL --> HKEX_NEWS
    COL --> BLOOMBERG
    COL --> NEWS_API

    COL -->|raw records| NORM
    COL -->|raw payloads| RAW

    NORM -->|canonical OHLCV| TS_DB
    NORM -->|canonical docs| DOC_DB

    DOC_DB -->|new doc events| SA
    SA -->|sentiment scores| DOC_DB

    TS_DB --> DQM
    DOC_DB --> DQM
    DQM --> HEALTH
```

### Key Architectural Decisions

**Event-driven enrichment**: The Sentiment_Analyser subscribes to a "document written" event rather than being called synchronously. This keeps ingestion latency low and allows the analyser to be scaled or replaced independently.

**Dual storage**: A time-series database (e.g. TimescaleDB or InfluxDB) handles OHLCV and metric queries efficiently; a document store (e.g. PostgreSQL JSONB or Elasticsearch) handles full-text search over filings and news. A separate raw-payload store (object storage or append-only table) retains original API responses for reprocessing.

**Idempotent writes**: The Normaliser deduplicates on (exchange, ticker, timestamp) for OHLCV and on (source_url, publication_timestamp) for documents before writing, making all collection jobs safe to retry.

**Retry with exponential back-off**: The Collector wraps every external call with a retry policy (max 3 attempts, base delay 1 s, multiplier 2) and logs failures with source, timestamp, and raw payload.

---

## Components and Interfaces

### Collector

Responsible for all outbound HTTP/WebSocket calls to external data sources.

```
interface CollectorJob {
  job_id:      string          // UUID
  job_type:    "ohlcv_realtime" | "ohlcv_backfill" | "filing" | "news"
  instruments: string[]        // tickers or universe identifiers
  date_range?: { from: ISO8601, to: ISO8601 }
  source:      string          // "HKEX" | "SSE" | "bloomberg" | configurable name
}

interface CollectorResult {
  job_id:       string
  records_fetched: number
  records_failed:  number
  errors:       CollectorError[]
  completed_at: ISO8601
}

interface CollectorError {
  source:     string
  timestamp:  ISO8601
  raw_payload: string   // original response body
  reason:     string
  retries:    number
}
```

**Retry policy**: max 3 retries, delays 1 s → 2 s → 4 s. After exhaustion the record is marked `failed` and a `CollectorError` is emitted.

**Authentication error handling**: If a source returns HTTP 401/403, the Collector logs the error and raises an operator alert without retrying until credentials are refreshed (Requirement 5.4).

### Normaliser

Transforms raw source records into canonical schemas and deduplicates.

```
interface OHLCVRecord {
  exchange:   "HKEX" | "SSE"
  ticker:     string           // e.g. "1072.HK"
  timestamp:  int64            // Unix milliseconds
  open:       Decimal
  high:       Decimal
  low:        Decimal
  close:      Decimal
  volume:     int64
  bar_type:   "tick" | "1m" | "1d"
  source_job: string           // job_id that produced this record
}

interface FilingRecord {
  filing_id:          string   // UUID, system-generated
  source_url:         string
  publication_ts:     int64    // Unix milliseconds
  stock_code:         string
  filing_type:        string
  title:              string
  full_text:          string
  raw_payload_ref:    string   // pointer to raw payload store
}

interface NewsRecord {
  article_id:         string   // UUID
  source_name:        string
  headline:           string
  publication_ts:     int64
  author?:            string
  body_text:          string
  ticker_tags:        string[]
  raw_payload_ref:    string
}
```

**Deduplication keys**:
- OHLCV: `(exchange, ticker, timestamp, bar_type)`
- Filings: `(source_url, publication_ts)`
- News: `(source_name, headline, publication_ts)`

### Sentiment_Analyser

Scores text documents and stores results alongside the originating record.

```
interface SentimentRequest {
  document_id:   string        // filing_id or article_id
  document_type: "filing" | "news"
  text:          string
  model_version: string
}

interface SentimentResult {
  document_id:      string
  document_type:    "filing" | "news"
  overall_score:    float      // [-1.0, 1.0]
  entity_scores:    EntityScore[]
  model_version:    string
  scored_at:        int64      // Unix milliseconds
}

interface EntityScore {
  ticker:  string
  score:   float               // [-1.0, 1.0]
}
```

**Model versioning**: Each `SentimentResult` carries `model_version`. On model upgrade, a re-score job iterates all stored documents, writes new `SentimentResult` records, and retains the old records — both are queryable by `model_version`.

### Store

Unified persistence layer exposing typed query interfaces.

```
// OHLCV queries
queryOHLCV(ticker, exchange, from_ts, to_ts, bar_type) → OHLCVRecord[]

// Universe queries
queryUniverse(universe_id, from_ts, to_ts) → OHLCVRecord[]

// Document queries
queryFilings(stock_code?, filing_type?, from_ts, to_ts) → FilingRecord[]
queryNews(ticker_tag?, source_name?, from_ts, to_ts) → NewsRecord[]

// Export
exportCSV(query_result) → bytes
exportJSON(query_result) → bytes

// Health
latestCollectionTimestamp(source, instrument) → int64
```

### Scheduler

Manages cron-based and event-driven job triggers.

| Job | Trigger | Instruments |
|-----|---------|-------------|
| `ohlcv_realtime` | Every 60 s during open sessions | Target_Equities + HSI + SSE Composite |
| `ohlcv_sector_daily` | Market close | Sector_Universe + Market_Universe |
| `filing_realtime` | Every 5 min during HKEX hours | Target_Equities + Sector_Universe |
| `filing_daily_sweep` | Daily 02:00 UTC | Target_Equities + Sector_Universe (7-day lookback) |
| `news_market_hours` | Every 15 min during market hours | Target_Equities + sector keywords |
| `news_off_hours` | Every 60 min outside market hours | Target_Equities + sector keywords |
| `dq_daily` | Daily 06:00 UTC | All instruments |

### Data Quality Monitor

Computes completeness metrics, detects anomalies, and exposes the health endpoint.

```
interface CompletenessMetric {
  instrument:   string
  source:       string
  date:         ISO8601
  expected:     int
  received:     int
  ratio:        float          // received / expected
}

interface PriceAnomaly {
  instrument:   string
  timestamp:    int64
  prior_close:  Decimal
  current_close: Decimal
  pct_change:   float
  flagged:      boolean
  confirmed_by_operator: boolean
}

// Health endpoint response
GET /health
→ {
    status: "ok" | "degraded",
    sources: {
      [source: string]: {
        [instrument: string]: { last_success_ts: int64 }
      }
    }
  }
```

---

## Data Models

### OHLCV Time-Series Table

```sql
CREATE TABLE ohlcv (
  exchange    VARCHAR(8)     NOT NULL,   -- 'HKEX' | 'SSE'
  ticker      VARCHAR(16)    NOT NULL,
  ts          BIGINT         NOT NULL,   -- Unix ms
  bar_type    VARCHAR(4)     NOT NULL,   -- 'tick'|'1m'|'1d'
  open        NUMERIC(18,6)  NOT NULL,
  high        NUMERIC(18,6)  NOT NULL,
  low         NUMERIC(18,6)  NOT NULL,
  close       NUMERIC(18,6)  NOT NULL,
  volume      BIGINT         NOT NULL,
  source_job  UUID,
  PRIMARY KEY (exchange, ticker, ts, bar_type)
);
-- Hypertable partition on ts (TimescaleDB) or equivalent
```

### Filing Document

```json
{
  "filing_id":       "uuid",
  "source_url":      "https://...",
  "publication_ts":  1700000000000,
  "stock_code":      "1072.HK",
  "filing_type":     "annual_report",
  "title":           "...",
  "full_text":       "...",
  "raw_payload_ref": "s3://raw-payloads/filings/uuid",
  "sentiment": [
    {
      "overall_score":  0.12,
      "entity_scores":  [{"ticker": "1072.HK", "score": 0.15}],
      "model_version":  "finbert-v2",
      "scored_at":      1700000060000
    }
  ]
}
```

### News Article Document

```json
{
  "article_id":      "uuid",
  "source_name":     "bloomberg",
  "headline":        "...",
  "publication_ts":  1700000000000,
  "author":          "...",
  "body_text":       "...",
  "ticker_tags":     ["1072.HK", "601012.SH"],
  "raw_payload_ref": "s3://raw-payloads/news/uuid",
  "sentiment": [
    {
      "overall_score":  -0.05,
      "entity_scores":  [{"ticker": "1072.HK", "score": -0.08}],
      "model_version":  "finbert-v2",
      "scored_at":      1700000045000
    }
  ]
}
```

### Completeness Metric

```sql
CREATE TABLE completeness_metrics (
  instrument  VARCHAR(16)   NOT NULL,
  source      VARCHAR(64)   NOT NULL,
  date        DATE          NOT NULL,
  expected    INT           NOT NULL,
  received    INT           NOT NULL,
  ratio       FLOAT         NOT NULL,
  PRIMARY KEY (instrument, source, date)
);
```

### Universe Membership

```sql
CREATE TABLE universe_membership (
  universe_id   VARCHAR(32)  NOT NULL,  -- 'sector' | 'market_hsi' | 'market_sse'
  ticker        VARCHAR(16)  NOT NULL,
  effective_from DATE        NOT NULL,
  effective_to   DATE,                  -- NULL = currently active
  PRIMARY KEY (universe_id, ticker, effective_from)
);
```

### Backfill Job Log

```sql
CREATE TABLE backfill_jobs (
  job_id        UUID         PRIMARY KEY,
  ticker        VARCHAR(16)  NOT NULL,
  source        VARCHAR(64)  NOT NULL,
  started_at    BIGINT       NOT NULL,
  completed_at  BIGINT,
  records_written INT,
  status        VARCHAR(16)  NOT NULL   -- 'running'|'completed'|'failed'
);
```


---

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system — essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Property 1: Normalisation completeness

*For any* raw source payload (OHLCV, filing, or news article) ingested by the Collector, the Normaliser SHALL produce a canonical record that contains all required fields with correctly typed values, and that record SHALL be written to the Store.

**Validates: Requirements 1.2, 5.2**

---

### Property 2: Collector retry and failure logging

*For any* malformed or incomplete OHLCV response from any source, the Collector SHALL attempt the request exactly 3 times (with exponential back-off), log an error entry containing the source name, timestamp, and raw payload for each failure, and mark the record as failed after all retries are exhausted.

**Validates: Requirements 1.3**

---

### Property 3: Exchange identifier persisted on every OHLCV record

*For any* OHLCV record written to the Store, the exchange field SHALL be present and SHALL equal one of the valid exchange identifiers {"HKEX", "SSE"}.

**Validates: Requirements 1.5**

---

### Property 4: Backfill gap logging

*For any* backfill request for a (ticker, date_range, source) combination where the source returns no data, the Collector SHALL emit a log entry containing the ticker identifier, the date range, and the source name.

**Validates: Requirements 2.3**

---

### Property 5: OHLCV deduplication

*For any* batch of OHLCV records that contains duplicates sharing the same (exchange, ticker, timestamp, bar_type) key, after the Normaliser processes the batch the Store SHALL contain exactly one record per unique key — no duplicates.

**Validates: Requirements 2.4**

---

### Property 6: Backfill job log completeness

*For any* completed backfill job, the job log entry SHALL contain the job completion timestamp, the target equity ticker, and the total number of records written.

**Validates: Requirements 2.5**

---

### Property 7: Market-cap-weighted sector index correctness

*For any* set of Sector_Universe constituents with associated closing prices and market capitalisations, the computed sector index value SHALL equal the market-cap-weighted average: `Σ(price_i × mktcap_i) / Σ(mktcap_i)`.

**Validates: Requirements 3.2**

---

### Property 8: Universe membership change recording

*For any* constituent addition or removal event in the Sector_Universe or Market_Universe, the system SHALL record the change in the universe_membership table with an effective date, and the removed constituent's historical records SHALL remain queryable.

**Validates: Requirements 3.4**

---

### Property 9: Universe query correctness

*For any* universe identifier and date-time range, a universe query SHALL return all and only the OHLCV Data_Points whose ticker belongs to that universe during the queried period and whose timestamp falls within the specified range.

**Validates: Requirements 3.5**

---

### Property 10: Filing record completeness

*For any* filing retrieved from the HKEX disclosure platform, the stored FilingRecord SHALL contain a unique filing_id, source_url, publication_ts, stock_code, filing_type, title, and full_text — all fields non-null.

**Validates: Requirements 4.2, 4.3**

---

### Property 11: Filing deduplication idempotence

*For any* filing already present in the Store (identified by source_url + publication_ts), attempting to ingest it again SHALL leave the Store with exactly one copy of that filing and SHALL emit a deduplication log event.

**Validates: Requirements 4.4**

---

### Property 12: News authentication error handling

*For any* authentication error (HTTP 401/403) returned by any news source API, the Collector SHALL log an entry containing the source name and timestamp, SHALL raise an operator alert, and SHALL make zero retry attempts.

**Validates: Requirements 5.4**

---

### Property 13: News query filter correctness

*For any* news query specifying a ticker_tag, source_name, and/or publication date range, all returned NewsRecords SHALL match every specified filter criterion, and no qualifying record in the Store SHALL be omitted from the result.

**Validates: Requirements 5.5**

---

### Property 14: Sentiment score range and entity completeness

*For any* text document (news article or filing) processed by the Sentiment_Analyser, the overall_score SHALL be in the range [-1.0, 1.0], and for each Target_Equity ticker mentioned in the text, the entity_scores array SHALL contain an entry for that ticker with a score also in [-1.0, 1.0].

**Validates: Requirements 6.2, 6.3**

---

### Property 15: Sentiment model version retention on re-score

*For any* document that has been scored under model version V1, after a re-score under model version V2, the Store SHALL contain both the V1 SentimentResult and the V2 SentimentResult, each carrying its respective model_version identifier.

**Validates: Requirements 6.4, 6.5**

---

### Property 16: Completeness metric computation

*For any* (source, instrument, date) tuple, the stored completeness metric ratio SHALL equal `received / expected`, where received and expected are the counts of Data_Points for that source, instrument, and date.

**Validates: Requirements 7.1**

---

### Property 17: Low-completeness alert content

*For any* completeness metric whose ratio is strictly less than 0.95, the system SHALL generate an alert that contains the instrument identifier, source name, date, and the observed completeness ratio.

**Validates: Requirements 7.2**

---

### Property 18: Price anomaly detection

*For any* sequence of OHLCV records for an instrument where a single-period close-to-close change exceeds 20%, the Data Quality Monitor SHALL detect and log each such anomaly with the instrument identifier and timestamp.

**Validates: Requirements 7.3**

---

### Property 19: Flagged anomaly records are not auto-deleted

*For any* OHLCV Data_Point that has been flagged as a price anomaly, the record SHALL remain retrievable from the Store unless an explicit operator confirmation to remove it has been recorded.

**Validates: Requirements 7.4**

---

### Property 20: Millisecond timestamp round-trip

*For any* OHLCV record written to the Store with a millisecond-precision timestamp, reading that record back SHALL return the identical timestamp value with no truncation or rounding.

**Validates: Requirements 8.1**

---

### Property 21: Raw payload retention

*For any* normalised record (OHLCV, filing, or news) written to the Store, the raw_payload_ref field SHALL be present and the referenced raw payload SHALL be retrievable from the raw payload store.

**Validates: Requirements 8.3**

---

### Property 22: Export format correctness

*For any* query result set, exporting as CSV and as JSON SHALL each produce a valid, parseable document that contains exactly the same records as the query result, with no records added or omitted.

**Validates: Requirements 8.4**

---

### Property 23: Archival instead of deletion

*For any* OHLCV or document record whose timestamp is older than the configured retention threshold, the archival process SHALL move the record to cold storage and SHALL NOT delete it from the system entirely — the record SHALL remain retrievable via the cold storage path.

**Validates: Requirements 8.5**

---

## Error Handling

### Collector Error Handling

| Scenario | Behaviour |
|----------|-----------|
| Malformed/incomplete OHLCV response | Log (source, ts, raw_payload), retry ×3 with 1s/2s/4s back-off, mark failed |
| HTTP 401/403 from news source | Log (source, ts), raise operator alert, no retry |
| HTTP 5xx / network timeout | Retry ×3 with exponential back-off, then log and mark failed |
| Empty backfill response | Log gap (ticker, date_range, source), continue job |
| Filing already ingested | Log deduplication event, skip write |

### Normaliser Error Handling

| Scenario | Behaviour |
|----------|-----------|
| Missing required field in raw payload | Log warning with field name and source, drop record, increment failed counter |
| Duplicate key on write | Silently skip (idempotent), log dedup event |
| Invalid numeric value (e.g. negative price) | Log anomaly, write record with anomaly flag set |

### Sentiment_Analyser Error Handling

| Scenario | Behaviour |
|----------|-----------|
| Model inference timeout | Log error with document_id, retry once, then mark sentiment as pending |
| Score outside [-1.0, 1.0] | Clamp to boundary, log warning with raw model output |
| Text too long for model context | Truncate to model max tokens, log truncation event |

### Data Quality Monitor Error Handling

| Scenario | Behaviour |
|----------|-----------|
| Expected count unavailable for instrument | Log warning, skip completeness metric for that instrument/date |
| Anomaly detection on insufficient history | Require minimum 2 prior periods; skip detection if history is shorter |

### General Principles

- All errors are logged with a structured JSON log entry containing: `component`, `error_type`, `source`, `timestamp`, `details`.
- Operator alerts are emitted to a configurable alerting channel (e.g. PagerDuty, Slack webhook).
- No error silently swallows data — every failure either retries, logs, or raises an alert.

---

## Testing Strategy

### Dual Testing Approach

The system uses both unit/example-based tests and property-based tests:

- **Unit tests**: verify specific examples, integration points, edge cases, and error conditions
- **Property tests**: verify universal correctness properties (Properties 1–23 above) across randomly generated inputs

### Property-Based Testing

**Library**: [Hypothesis](https://hypothesis.readthedocs.io/) (Python) or [fast-check](https://fast-check.dev/) (TypeScript/JavaScript), depending on implementation language.

Each property test:
- Runs a minimum of **100 iterations**
- Is tagged with a comment referencing the design property:
  `# Feature: market-data-intelligence, Property N: <property_text>`
- Uses mocks/stubs for external APIs and the Store to keep tests fast and deterministic

**Properties covered by PBT** (from the Correctness Properties section):
Properties 1–23 map directly to property-based tests. Properties that involve external services (e.g. latency SLAs) use mocked adapters so the logic under test is isolated.

### Integration Tests

The following acceptance criteria are best validated by integration tests (1–3 representative examples each):

- **1.1 / 1.4**: Scheduler fires collection jobs at ≤60s intervals (mocked clock)
- **2.1 / 2.2**: Backfill retrieves full date range from mocked source
- **3.1 / 3.3**: Universe and index collection coverage
- **4.1**: Filing retrieved within 5 minutes of publication (mocked HKEX platform)
- **5.3**: News collection interval respects market-hours schedule
- **5.6**: News backfill up to source's max lookback
- **6.1**: Sentiment scored within 60 seconds of ingestion (mocked analyser)
- **8.2**: Time-range query latency under 2 seconds for 10M-record dataset (load test)

### Smoke Tests

- **4.5**: Daily sweep job configured with 7-day lookback
- **5.1**: Collector configuration contains Bloomberg + ≥2 additional sources

### Unit Tests

Focus areas:
- Normaliser field mapping for each source format (HKEX, SSE, Bloomberg, other news APIs)
- Retry logic: correct delay sequence (1s, 2s, 4s), correct retry count
- Deduplication key construction for each record type
- Completeness ratio calculation edge cases (zero expected, zero received)
- Anomaly threshold boundary (exactly 20% change: not flagged; 20.001%: flagged)
- Sentiment score clamping at ±1.0
- Export format validation (CSV header row, JSON array structure)

### Test Data Strategy

- Use factories/generators to produce realistic but randomised test data
- Maintain a small set of golden fixtures for regression testing against known source formats
- Raw payload fixtures captured from each external source for normaliser unit tests
