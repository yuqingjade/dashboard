# Requirements Document

## Introduction

A real-time financial dashboard implementing a long/short pair trade analysis between Dongfang Electric Corporation (1072.HK, long leg) and LONGi Green Energy Technology (601012.SH, short leg). The dashboard comprises three core analytical modules: news clustering and keyword extraction (Module A), sentiment analysis with price correlation (Module B), and trend visualization with macro overlay (Module C). The system ingests financial news from multiple sources, applies NLP-based analysis, and renders interactive charts to support investment decision-making for this pair trade thesis.

## Glossary

- **Dashboard**: The web-based or notebook-based front-end rendering all three modules
- **Pair_Trade**: A market-neutral strategy going long 1072.HK and short 601012.SH simultaneously
- **News_Scraper**: The component responsible for fetching headlines and article text from external news sources
- **Article_Store**: The persistent storage layer holding raw and processed article data
- **Clustering_Engine**: The component that groups articles into thematic clusters using LLM or embedding-based methods
- **Sentiment_Scorer**: The component that assigns a numeric sentiment score to each article
- **Price_Feed**: The component that fetches historical and real-time OHLCV data for both tickers
- **Macro_Feed**: The component that fetches macro indicator time series (electricity generation, UHV investment, solar ASP)
- **Renderer**: The component that produces charts and visualizations using Plotly or Matplotlib
- **TF-IDF**: Term Frequency–Inverse Document Frequency, a statistical keyword extraction method
- **FinBERT**: A BERT-based model fine-tuned on financial text for sentiment classification
- **UHV**: Ultra-High Voltage transmission infrastructure, a key policy driver for Dongfang Electric
- **ASP**: Average Selling Price, used here for solar module pricing as a proxy for LONGi margin pressure
- **Sentiment_Score**: A numeric value in the range [–1, +1] representing bearish to bullish sentiment
- **Theme**: One of five article categories: Policy, Orders/Backlog, Earnings, Macro, Competition
- **Indexed_Price**: Price series normalized to 100 at a common start date for relative performance comparison

---

## Requirements

### Requirement 1: News Ingestion

**User Story:** As an analyst, I want to scrape financial news headlines and article text for both tickers from multiple sources, so that I have a comprehensive, up-to-date corpus for downstream NLP analysis.

#### Acceptance Criteria

1. THE News_Scraper SHALL fetch headlines and article snippets for 1072.HK and 601012.SH from Reuters, Bloomberg, Caixin, and 财联社 covering a rolling 6-month lookback window.
2. WHEN the News_Scraper fetches articles, THE News_Scraper SHALL store each article with the fields: ticker, source, headline, body_snippet, published_at (UTC timestamp), and url.
3. WHEN a duplicate article is detected (same url or same headline within 24 hours for the same ticker), THE News_Scraper SHALL discard the duplicate and retain the earliest record.
4. WHEN a news source is unreachable, THE News_Scraper SHALL log the failure with source name, timestamp, and HTTP status code, and continue fetching from remaining sources.
5. THE News_Scraper SHALL complete a full refresh cycle for both tickers within 10 minutes.
6. THE Article_Store SHALL retain articles for a minimum of 6 months from the published_at date.

---

### Requirement 2: Article Clustering and Keyword Extraction (Module A)

**User Story:** As an analyst, I want articles clustered into thematic groups and top keywords extracted per cluster, so that I can understand the dominant news narratives driving each stock.

#### Acceptance Criteria

1. THE Clustering_Engine SHALL assign each article to exactly one of the five Themes: Policy, Orders/Backlog, Earnings, Macro, or Competition.
2. WHEN the Clustering_Engine processes a batch of articles, THE Clustering_Engine SHALL use either LLM-based zero-shot classification (Claude API or OpenAI API) or sentence-embedding cosine similarity to assign Theme labels.
3. THE Clustering_Engine SHALL extract the top 10 keywords per Theme per ticker using TF-IDF scoring or LLM-based extraction.
4. WHEN fewer than 5 articles exist for a given Theme and ticker combination, THE Clustering_Engine SHALL label that Theme as "Insufficient Data" rather than producing keywords.
5. THE Renderer SHALL display a side-by-side keyword cloud or horizontal bar chart showing top keywords per Theme for 1072.HK and 601012.SH.
6. THE Renderer SHALL display a theme distribution bar chart showing the percentage of articles per Theme for each ticker, enabling divergence comparison.
7. WHEN the user selects a Theme in the dashboard, THE Dashboard SHALL display the list of article headlines assigned to that Theme for the selected ticker.

---

### Requirement 3: Sentiment Analysis (Module B)

**User Story:** As an analyst, I want each article scored for sentiment and aggregated by week, so that I can track sentiment trends and correlate them with price movements.

#### Acceptance Criteria

1. THE Sentiment_Scorer SHALL assign a Sentiment_Score in the range [–1.0, +1.0] to each article using FinBERT inference or prompt-based scoring via Claude API or OpenAI API.
2. WHEN FinBERT is used, THE Sentiment_Scorer SHALL map FinBERT output labels to scores: positive → +1.0, neutral → 0.0, negative → –1.0, weighted by the model's confidence probability.
3. THE Sentiment_Scorer SHALL aggregate article-level scores into a weekly mean Sentiment_Score for each ticker, weighted by article recency within the week (more recent articles weighted higher).
4. THE Renderer SHALL plot a dual-line time series chart showing weekly mean Sentiment_Score for 1072.HK and 601012.SH over the 6-month window.
5. WHEN earnings release dates or policy announcement dates are provided, THE Renderer SHALL annotate those dates as vertical markers on the sentiment time series chart.
6. THE Dashboard SHALL compute and display the Pearson correlation coefficient between the weekly sentiment series and the weekly price return series for each ticker, with a 0-week, 1-week, and 2-week lag.
7. IF the Sentiment_Scorer cannot score an article due to API failure or model error, THEN THE Sentiment_Scorer SHALL log the article id and error reason, and exclude the article from weekly aggregation.

---

### Requirement 4: Price and Macro Data Ingestion

**User Story:** As an analyst, I want historical price data for both tickers and macro indicator time series, so that I can overlay fundamental drivers on the performance chart.

#### Acceptance Criteria

1. THE Price_Feed SHALL fetch daily OHLCV data for 1072.HK and 601012.SH covering the same 6-month lookback window used for news ingestion.
2. THE Price_Feed SHALL source 1072.HK data from HKEX-compatible data providers (e.g., Yahoo Finance, yfinance library) and 601012.SH data from A-share compatible providers.
3. THE Macro_Feed SHALL fetch monthly China electricity generation growth (YoY %) from the National Bureau of Statistics or equivalent public API.
4. THE Macro_Feed SHALL fetch quarterly UHV investment data (CNY billion) from NDRC announcements or equivalent public source.
5. THE Macro_Feed SHALL fetch monthly solar module ASP index (USD/W) from OPIS, PVInsights, or equivalent public source.
6. WHEN a data provider returns missing values for a trading day, THE Price_Feed SHALL forward-fill the previous available close price and flag the imputed values in the dataset.
7. IF a macro data source is unavailable, THEN THE Macro_Feed SHALL use the most recently cached values and display a staleness warning in the dashboard indicating the last successful fetch date.

---

### Requirement 5: Trend Visualization and Macro Overlay (Module C)

**User Story:** As an analyst, I want a multi-panel chart showing relative price performance indexed to 100 alongside macro indicators, so that I can visually assess how macro trends explain the pair trade divergence.

#### Acceptance Criteria

1. THE Renderer SHALL compute Indexed_Price for both tickers by setting the price on the first trading day of the 6-month window to 100 and scaling subsequent prices proportionally.
2. THE Renderer SHALL plot Indexed_Price for 1072.HK and 601012.SH on a shared axis in the top panel of the multi-panel dashboard.
3. THE Renderer SHALL overlay China electricity generation growth (YoY %) as a secondary y-axis line on the top panel.
4. THE Renderer SHALL display UHV investment data as a bar chart in a dedicated middle panel, aligned to the same time axis as the price panel.
5. THE Renderer SHALL display the solar module ASP index as a line chart in a dedicated lower panel, aligned to the same time axis.
6. THE Renderer SHALL display a volume and momentum panel showing 20-day rolling average volume and RSI(14) for both tickers.
7. WHEN the user hovers over any data point in the dashboard, THE Dashboard SHALL display a tooltip showing the date, value, and series name for that point.
8. THE Renderer SHALL produce all charts using Plotly for interactivity, with a fallback static export using Matplotlib.

---

### Requirement 6: Dashboard Composition and Refresh

**User Story:** As an analyst, I want the dashboard to refresh automatically and present all three modules in a unified view, so that I can monitor the pair trade in near real-time without manual intervention.

#### Acceptance Criteria

1. THE Dashboard SHALL present Module A (news clustering), Module B (sentiment analysis), and Module C (trend visualization) in a single scrollable page or tabbed layout.
2. THE Dashboard SHALL refresh all data modules on a configurable schedule, with a default refresh interval of 60 minutes.
3. WHEN a refresh cycle completes, THE Dashboard SHALL display the last updated timestamp for each module independently.
4. WHEN the user triggers a manual refresh, THE Dashboard SHALL re-run the News_Scraper, Sentiment_Scorer, and Price_Feed pipelines and update all charts within 15 minutes.
5. THE Dashboard SHALL be renderable as a Jupyter notebook or as a standalone web application using Dash or Streamlit.
6. IF a module fails to refresh, THEN THE Dashboard SHALL display the most recently cached output for that module and show an error banner indicating the module name and failure reason.
