"""Pipeline assembly — wires all components together."""

from __future__ import annotations

from collector.client import CollectorClient
from collector.filing_collector import HKEXFilingCollector
from collector.market_collectors import HKEXMarketCollector, SSEMarketCollector
from collector.news_collector import NewsCollector, NewsSourceConfig
from collector.universe_collector import UniverseCollector
from normaliser.normaliser import Normaliser
from scheduler.market_calendar import MarketCalendar
from scheduler.scheduler import Scheduler
from store.database import create_all_tables, get_engine
from store.raw_payload_store import RawPayloadStore
from store.store import Store


def build_pipeline(
    db_url: str = "sqlite:///./dev.db",
    raw_payloads_dir: str = "./raw_payloads",
) -> dict:
    """Build and return all pipeline components wired together.

    Returns a dict with keys: engine, store, raw_store, normaliser,
    hkex_collector, sse_collector, filing_collector, news_collector,
    universe_collector, scheduler, market_calendar
    """
    # 1. Database
    engine = get_engine(db_url)
    create_all_tables(engine)

    # 2. Core stores and normaliser
    store = Store(engine)
    raw_store = RawPayloadStore(raw_payloads_dir)
    normaliser = Normaliser()

    # 3. Collector clients
    hkex_client = CollectorClient("HKEX")
    sse_client = CollectorClient("SSE")

    # 4. Collectors
    hkex_collector = HKEXMarketCollector(
        client=hkex_client,
        raw_store=raw_store,
        normaliser=normaliser,
    )
    sse_collector = SSEMarketCollector(
        client=sse_client,
        raw_store=raw_store,
        normaliser=normaliser,
    )
    filing_collector = HKEXFilingCollector(
        client=hkex_client,
        raw_store=raw_store,
        normaliser=normaliser,
        store=store,
    )
    news_collector = NewsCollector(
        client=hkex_client,
        raw_store=raw_store,
        normaliser=normaliser,
        store=store,
        sources=[
            NewsSourceConfig(name="bloomberg", base_url="https://api.bloomberg.example.com/news"),
            NewsSourceConfig(name="reuters", base_url="https://api.reuters.example.com/news"),
            NewsSourceConfig(name="ft", base_url="https://api.ft.example.com/news"),
        ],
    )
    universe_collector = UniverseCollector(
        client=hkex_client,
        raw_store=raw_store,
        normaliser=normaliser,
        store=store,
        engine=engine,
    )

    # 5. Scheduler
    market_calendar = MarketCalendar()
    scheduler = Scheduler(market_calendar)

    # 6. Register jobs
    def ohlcv_realtime_fn() -> None:
        hkex_collector.collect(["1072.HK"], "rt_job")
        sse_collector.collect(["601012.SH"], "rt_job")

    def ohlcv_sector_daily_fn() -> None:
        universe_collector.collect_daily("sector", "daily_job")

    def filing_realtime_fn() -> None:
        filing_collector.collect(["1072"], "filing_rt")

    def filing_daily_sweep_fn() -> None:
        filing_collector.sweep(["1072"])

    def news_market_hours_fn() -> None:
        news_collector.collect(["Dongfang Electric", "LONGi Green Energy"], "news_mh")

    def news_off_hours_fn() -> None:
        news_collector.collect(["Dongfang Electric", "LONGi Green Energy"], "news_oh")

    dq_daily_fn = lambda: None  # noqa: E731

    scheduler.register_jobs(
        ohlcv_realtime_fn=ohlcv_realtime_fn,
        ohlcv_sector_daily_fn=ohlcv_sector_daily_fn,
        filing_realtime_fn=filing_realtime_fn,
        filing_daily_sweep_fn=filing_daily_sweep_fn,
        news_market_hours_fn=news_market_hours_fn,
        news_off_hours_fn=news_off_hours_fn,
        dq_daily_fn=dq_daily_fn,
    )

    return {
        "engine": engine,
        "store": store,
        "raw_store": raw_store,
        "normaliser": normaliser,
        "hkex_collector": hkex_collector,
        "sse_collector": sse_collector,
        "filing_collector": filing_collector,
        "news_collector": news_collector,
        "universe_collector": universe_collector,
        "scheduler": scheduler,
        "market_calendar": market_calendar,
    }
