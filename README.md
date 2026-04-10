# Dongfang / LONGi Pair Trade Dashboard

A financial analytics dashboard for monitoring and analyzing a pair trade between two Chinese renewable energy companies:

- **Long leg**: Dongfang Electric Corporation (1072.HK)
- **Short leg**: LONGi Green Energy Technology (601012.SH)

The system ingests financial news from multiple sources, applies NLP-driven sentiment and theme analysis, overlays price and macro data, and renders interactive visualizations to support investment decision-making.

## Features

- **Multi-source news ingestion** from Reuters, Bloomberg, Caixin, and CLS (财联社) with automatic deduplication
- **Theme classification** across 5 categories (Policy, Orders/Backlog, Earnings, Macro, Competition) using LLM zero-shot classification with embedding and TF-IDF fallbacks
- **Sentiment scoring** via FinBERT with recency-weighted weekly aggregation and Pearson correlation at lags 0/1/2 weeks
- **Price and macro overlay** with indexed prices, electricity growth, UHV investment, solar ASP, volume MA, and RSI
- **Interactive Plotly charts** with hover tooltips, theme drill-down, and tabbed layout
- **Scheduled refresh** via APScheduler (default hourly) with manual refresh support
- **Graceful degradation** -- individual source/module failures are isolated with cached fallbacks

## Architecture

```
News Sources (Reuters, CLS, etc.)
       |
   NewsScraper (dedup: SHA-256 + headline window)
       |
   ArticleStore (SQLite)
       |
   ClusteringEngine (LLM -> Embedding -> TF-IDF fallback)
       |
   SentimentScorer (FinBERT + weekly aggregation)
       |
   Module A: News Clustering (keyword bars + theme distribution)
   Module B: Sentiment Analysis (time series + correlation table)
       |
   PriceFeed (yfinance + akshare) + MacroFeed (NBS, NDRC, PVInsights)
       |
   Module C: Price & Macro Overlay (4-panel: indexed price, UHV, solar ASP, volume/RSI)
       |
   Dashboard (Dash app, tabbed layout)
```

## Project Structure

```
dashboard/
├── app.py                          # Entry point
├── requirements.txt                # Python dependencies
├── data/
│   ├── articles.db                 # SQLite database
│   ├── macro/                      # Cached macro indicator parquet files
│   └── prices/                     # Cached price data parquet files
├── src/
│   ├── ingestion/
│   │   ├── news_scraper.py         # Multi-source news fetching & deduplication
│   │   ├── price_feed.py           # OHLCV data (yfinance + akshare)
│   │   └── macro_feed.py           # Macro indicators (electricity, UHV, solar ASP)
│   ├── models/
│   │   ├── models.py               # Dataclasses (Article, PriceRow, MacroSeries, etc.)
│   │   └── article_store.py        # SQLite-backed article persistence
│   ├── nlp/
│   │   ├── clustering_engine.py    # Theme classification & keyword extraction
│   │   └── sentiment_scorer.py     # FinBERT scoring & weekly aggregation
│   ├── rendering/
│   │   └── renderer.py             # Plotly chart generation (Modules A, B, C)
│   └── dashboard/
│       └── __init__.py             # Dashboard composition & Dash app
└── tests/
    ├── test_news_scraper.py
    ├── test_article_store.py
    ├── test_sentiment_scorer.py
    ├── test_clustering_engine.py
    ├── test_price_feed_macro_feed.py
    ├── test_renderer_module_a.py
    ├── test_renderer_module_b.py
    ├── test_renderer_module_c.py
    └── test_dashboard.py
```

## Tech Stack

| Layer | Libraries |
|---|---|
| Web framework | Dash, Plotly |
| Data processing | pandas, pyarrow |
| NLP / ML | transformers (FinBERT), sentence-transformers, scikit-learn |
| LLM classification | anthropic / openai (optional) |
| Market data | yfinance (HKEX), akshare (A-shares) |
| HTTP | httpx (async) |
| Storage | SQLite, Parquet |
| Scheduling | APScheduler |
| Testing | pytest, hypothesis, scipy |

## Getting Started

### Prerequisites

- Python 3.12+

### Installation

```bash
git clone <repository-url>
cd dashboard
pip install -r requirements.txt
```

### Configuration

The following environment variables are **optional** and enable LLM-based theme classification (falls back to embedding/TF-IDF otherwise):

```bash
export OPENAI_API_KEY="sk-..."        # Uses gpt-4o-mini
# or
export ANTHROPIC_API_KEY="sk-ant-..."  # Uses claude-3-haiku
```

### Running

```bash
python app.py
```

The dashboard will be available at **http://localhost:8050**.

## Dashboard Modules

### Module A -- News Clustering

- Horizontal bar charts showing top TF-IDF keywords per theme for each ticker
- Theme distribution chart (% of articles per theme, grouped by ticker)
- Click-through drill-down to view article headlines by theme

### Module B -- Sentiment Analysis

- Dual-line time series of weekly recency-weighted sentiment for both tickers
- Event annotations for earnings releases and policy dates
- Correlation table showing Pearson r between sentiment and price returns at lags 0, 1, and 2 weeks

### Module C -- Price & Macro Overlay

Four-panel interactive figure:
1. **Indexed price** (base=100) with electricity growth YoY% overlay (dual y-axes)
2. **UHV investment** (CNY billion, bar chart)
3. **Solar ASP** (USD/Watt, line chart)
4. **Volume** (20-day moving average) with RSI(14)

## Data Sources

| Source | Data | Ticker |
|---|---|---|
| Yahoo Finance | OHLCV prices | 1072.HK |
| akshare | OHLCV prices, macro indicators | 601012.SH |
| Reuters RSS | News articles | Both |
| CLS (财联社) | News articles | Both |
| NBS (via akshare) | Electricity growth YoY% | -- |
| NDRC | UHV investment | -- |
| PVInsights / OPIS | Solar module ASP | -- |

## Testing

```bash
pytest tests/ -v
```

The test suite includes:
- **Unit tests** with mocked data sources
- **Property-based tests** (Hypothesis, 100+ examples per property) verifying 8 correctness invariants:
  1. Deduplication preserves the earliest record
  2. Sentiment scores are bounded to [-1.0, +1.0]
  3. Weekly aggregation equals recency-weighted mean
  4. Indexed price starts at base 100 on day 1
  5. Every article is assigned exactly one theme
  6. Fewer than 5 articles yields "Insufficient Data"
  7. Forward-fill imputation flag consistency
  8. Correlation at lag N matches scipy.pearsonr on shifted series
- **Integration tests** for end-to-end pipeline wiring, refresh SLA, and error handling

## License

All rights reserved.
