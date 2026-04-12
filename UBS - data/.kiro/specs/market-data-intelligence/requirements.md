# Requirements Document

## Introduction

A financial market intelligence data collection system that aggregates real-time and historical market data, news sentiment, and regulatory filings for targeted equities (Dongfang Electric 1072.HK and LONGi Green Energy 601012.SH), their sector (energy), and the broader market. The system ingests structured price/volume data from HKEX and Shanghai Stock Exchange, unstructured text from Bloomberg, HKEX news filings, and general financial news sources, and produces a unified, queryable dataset for downstream analysis and modelling.

## Glossary

- **System**: The market-data-intelligence data collection system as a whole
- **Collector**: The component responsible for fetching data from external sources
- **Normaliser**: The component that transforms raw source data into a canonical internal schema
- **Sentiment_Analyser**: The component that scores news and filing text for sentiment
- **Store**: The persistent storage layer (time-series + document)
- **Scheduler**: The component that triggers periodic and event-driven collection jobs
- **Target_Equity**: A specific stock tracked by the system (1072.HK or 601012.SH)
- **Sector_Universe**: The set of energy-sector equities used for sector-level aggregation
- **Market_Universe**: The set of equities representing the overall market index (e.g. HSI, SSE Composite)
- **HKEX**: Hong Kong Exchanges and Clearing Limited
- **SSE**: Shanghai Stock Exchange
- **Filing**: An official regulatory document published on HKEX or SSE disclosure platforms
- **Sentiment_Score**: A numeric value in the range [-1.0, 1.0] representing negative-to-positive sentiment
- **OHLCV**: Open, High, Low, Close, Volume — the canonical price record format
- **Data_Point**: A single timestamped record in the Store
- **Backfill**: The process of collecting historical data for a date range prior to system initialisation

---

## Requirements

### Requirement 1: Real-Time Market Data Collection for Target Equities

**User Story:** As a quantitative analyst, I want real-time OHLCV data for 1072.HK and 601012.SH, so that I can monitor intraday price movements and feed live signals into models.

#### Acceptance Criteria

1. WHEN a trading session is open on HKEX or SSE, THE Collector SHALL fetch OHLCV data for each Target_Equity at intervals no greater than 60 seconds.
2. WHEN a new OHLCV record is fetched, THE Normaliser SHALL transform it into the canonical OHLCV schema before writing to the Store.
3. WHEN the Collector receives a malformed or incomplete OHLCV response from a source, THE Collector SHALL log the error with source name, timestamp, and raw payload, and SHALL retry the request up to 3 times with exponential back-off before marking the record as failed.
4. WHILE a trading session is open, THE Scheduler SHALL maintain continuous collection without gaps exceeding 60 seconds per Target_Equity.
5. THE Store SHALL record the source exchange identifier (HKEX or SSE) alongside every OHLCV Data_Point.

---

### Requirement 2: Historical Market Data Backfill for Target Equities

**User Story:** As a data engineer, I want to backfill all available historical OHLCV data for 1072.HK and 601012.SH, so that models have a complete time series from each stock's listing date.

#### Acceptance Criteria

1. WHEN a Backfill job is initiated for a Target_Equity, THE Collector SHALL retrieve daily OHLCV records from the stock's earliest available date on the source exchange up to the current date.
2. WHEN a Backfill job is initiated for a Target_Equity, THE Collector SHALL also retrieve intraday tick or minute-bar data for any period for which the source provides it.
3. IF a Backfill request for a date range returns no data from the source, THEN THE Collector SHALL log the gap with the Target_Equity identifier, date range, and source name.
4. THE Normaliser SHALL deduplicate records with identical exchange, ticker, and timestamp before writing to the Store.
5. WHEN a Backfill job completes, THE System SHALL record the job completion timestamp, the Target_Equity, and the total number of records written.

---

### Requirement 3: Sector-Level and Market-Level Data Collection

**User Story:** As a portfolio manager, I want aggregated energy-sector and broad-market data, so that I can contextualise Target_Equity performance against peers and the overall market.

#### Acceptance Criteria

1. THE Collector SHALL collect daily OHLCV data for all constituents of the Sector_Universe and the Market_Universe.
2. WHEN daily market close data is available, THE Normaliser SHALL compute and store a market-cap-weighted sector index value for the Sector_Universe.
3. THE Collector SHALL collect the official HSI index level and SSE Composite index level at the same frequency as Target_Equity real-time collection during open trading sessions.
4. WHEN a constituent is added to or removed from the Sector_Universe or Market_Universe, THE System SHALL record the change with an effective date and continue collecting data for removed constituents as historical records.
5. THE Store SHALL allow queries that return all Data_Points for a given universe (Target_Equity, Sector_Universe, or Market_Universe) within a specified date-time range.

---

### Requirement 4: HKEX News and Regulatory Filing Collection

**User Story:** As a compliance analyst, I want all HKEX filings related to 1072.HK and energy-sector stocks, so that I can track material disclosures and regulatory events.

#### Acceptance Criteria

1. WHEN a new filing is published on the HKEX disclosure platform (https://www1.hkexnews.hk/search/titlesearch.xhtml) for a Target_Equity or any Sector_Universe constituent, THE Collector SHALL retrieve the filing within 5 minutes of publication.
2. THE Collector SHALL retrieve the full text content of each filing in addition to its metadata (title, date, stock code, filing type).
3. THE Store SHALL persist each filing with a unique filing identifier, source URL, publication timestamp, associated stock code, and full text content.
4. WHEN a filing has already been stored with the same source URL and publication timestamp, THE Collector SHALL skip re-ingestion and log a deduplication event.
5. THE Collector SHALL perform a daily sweep of the HKEX disclosure platform to retrieve any filings missed during real-time collection, covering the prior 7 days.

---

### Requirement 5: Financial News Collection from Bloomberg and Other Sources

**User Story:** As a research analyst, I want financial news articles from Bloomberg and other sources related to Target_Equities and the energy sector, so that I can track market narratives and sentiment drivers.

#### Acceptance Criteria

1. THE Collector SHALL collect news articles from Bloomberg, and at least two additional configurable financial news sources, for queries matching Target_Equity names, tickers, and energy-sector keywords.
2. WHEN a news article is collected, THE Normaliser SHALL extract and store: headline, publication timestamp, source name, author (where available), article body text, and associated ticker tags.
3. THE Collector SHALL perform news collection at intervals no greater than 15 minutes during market hours and no greater than 60 minutes outside market hours.
4. IF a news source API returns an authentication error, THEN THE Collector SHALL log the error with source name and timestamp, and SHALL alert the operator without retrying until credentials are refreshed.
5. THE Store SHALL support querying news articles by ticker tag, source name, and publication date range.
6. THE Collector SHALL backfill historical news articles for each configured source up to the maximum lookback period supported by that source's API.

---

### Requirement 6: Sentiment Analysis of News and Filings

**User Story:** As a quantitative analyst, I want sentiment scores attached to every news article and filing, so that I can incorporate text-derived signals into trading models.

#### Acceptance Criteria

1. WHEN a news article or filing is written to the Store, THE Sentiment_Analyser SHALL compute a Sentiment_Score for the full text and store it alongside the record within 60 seconds of ingestion.
2. THE Sentiment_Analyser SHALL produce a Sentiment_Score in the range [-1.0, 1.0] for every article and filing, where -1.0 represents maximally negative and 1.0 represents maximally positive sentiment.
3. THE Sentiment_Analyser SHALL also produce entity-level Sentiment_Scores for each identified Target_Equity ticker mentioned in the text.
4. WHEN the Sentiment_Analyser model version is updated, THE System SHALL re-score all previously stored articles and filings and record both the old and new scores with their respective model version identifiers.
5. FOR ALL articles and filings, the Sentiment_Analyser SHALL store the model version identifier alongside each Sentiment_Score to ensure reproducibility.

---

### Requirement 7: Data Quality and Completeness Monitoring

**User Story:** As a data engineer, I want automated data quality checks and gap detection, so that I can ensure the dataset is complete and reliable before it is used in models.

#### Acceptance Criteria

1. THE System SHALL compute and store a daily data completeness metric per source and per instrument, defined as the ratio of received Data_Points to expected Data_Points for each trading day.
2. WHEN the daily completeness metric for any instrument falls below 95%, THE System SHALL generate an alert containing the instrument identifier, source, date, and observed completeness ratio.
3. THE System SHALL detect and log price anomalies where a single-period price change for any instrument exceeds 20% relative to the prior period close.
4. WHEN a price anomaly is detected, THE System SHALL flag the affected Data_Points and SHALL NOT remove them from the Store without explicit operator confirmation.
5. THE System SHALL expose a health-check endpoint that returns the timestamp of the most recent successful collection per source and per instrument.

---

### Requirement 8: Data Storage and Retrieval

**User Story:** As a data engineer, I want a well-structured, performant storage layer, so that downstream consumers can query historical and real-time data efficiently.

#### Acceptance Criteria

1. THE Store SHALL retain all OHLCV Data_Points with millisecond timestamp precision.
2. THE Store SHALL support time-range queries returning OHLCV data for a single instrument within a 1-year window in under 2 seconds for datasets up to 10 million records.
3. THE Store SHALL retain raw source payloads alongside normalised records to allow reprocessing without re-fetching from external sources.
4. THE System SHALL support data export in CSV and JSON formats for any query result set.
5. WHERE a data retention policy is configured, THE Store SHALL archive records older than the retention threshold to cold storage rather than deleting them.
