"""Cache raw downloads to parquet and reload them."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from us_sector_strategy.data.fetcher import (
    fetch_us_sectors,
    fetch_jp_sectors,
)

RAW_DIR = Path(__file__).parents[4] / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)


def _parquet_path(name: str) -> Path:
    return RAW_DIR / f"{name}.parquet"


def load_us_sectors(start: str, end: str, *, refresh: bool = False) -> pd.DataFrame:
    """Return US sector ETF daily data, using a local cache when available.

    Parameters
    ----------
    start, end:
        Date strings accepted by yfinance (e.g. "2015-01-01").
    refresh:
        Force re-download even if a cached file exists.
    """
    path = _parquet_path("us_sectors")
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    df = fetch_us_sectors(start, end)
    df.to_parquet(path)
    return df


def load_jp_sectors(start: str, end: str, *, refresh: bool = False) -> pd.DataFrame:
    """Return Japan sector ETF daily data, using a local cache when available."""
    path = _parquet_path("jp_sectors")
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    df = fetch_jp_sectors(start, end)
    df.to_parquet(path)
    return df
