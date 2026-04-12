"""Database engine and base setup for the market-data-intelligence store."""

from sqlalchemy import create_engine, Engine
from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    pass


def get_engine(url: str) -> Engine:
    return create_engine(url)


def create_all_tables(engine: Engine) -> None:
    Base.metadata.create_all(engine)
