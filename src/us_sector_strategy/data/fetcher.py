"""Download OHLCV data for US and Japan sector ETFs via yfinance."""

from __future__ import annotations

import yfinance as yf
import pandas as pd

# ---------------------------------------------------------------------------
# Universe definitions
# ---------------------------------------------------------------------------

US_SECTOR_ETFS: dict[str, str] = {
    "XLC": "Communication Services",
    "XLY": "Consumer Discretionary",
    "XLP": "Consumer Staples",
    "XLE": "Energy",
    "XLF": "Financial",
    "XLV": "Health Care",
    "XLI": "Industrials",
    "XLB": "Materials",
    "XLRE": "Real Estate",
    "XLK": "Technology",
    "XLU": "Utilities",
}

# Tokyo Stock Exchange sector ETFs (NEXT FUNDS series)
# Note: 1616.T (Securities) was delisted and removed from the universe.
JP_SECTOR_ETFS: dict[str, str] = {
    "1615.T": "Banks",
    "1617.T": "Foods",
    "1618.T": "Energy Resources",
    "1619.T": "Construction & Materials",
    "1620.T": "Raw Materials & Chemicals",
    "1621.T": "Pharmaceutical",
    "1622.T": "Automobiles & Transportation Equipment",
    "1623.T": "Steel & Nonferrous Metals",
    "1624.T": "Machinery",
    "1625.T": "Electric Appliances & Precision Instruments",
    "1626.T": "IT & Services, Others",
    "1627.T": "Electric Power & Gas",
    "1628.T": "Transportation & Logistics",
    "1629.T": "Real Estate",
    "1630.T": "Retail Trade",
}


def fetch_daily(
    tickers: list[str],
    start: str,
    end: str,
    *,
    auto_adjust: bool = True,
) -> pd.DataFrame:
    """Download daily OHLCV for a list of tickers.

    Returns a MultiIndex DataFrame with levels (field, ticker).
    Fields: Open, High, Low, Close, Volume.
    """
    raw = yf.download(
        tickers,
        start=start,
        end=end,
        auto_adjust=auto_adjust,
        group_by="column",
        threads=False,   # threads=True causes SQLite lock errors on Python 3.8
        progress=False,
    )
    # yfinance returns (field, ticker) MultiIndex columns
    return raw


def fetch_us_sectors(start: str, end: str) -> pd.DataFrame:
    """Download daily data for all US sector ETFs."""
    return fetch_daily(list(US_SECTOR_ETFS.keys()), start, end)


def fetch_jp_sectors(start: str, end: str) -> pd.DataFrame:
    """Download daily data for all Japan sector ETFs."""
    return fetch_daily(list(JP_SECTOR_ETFS.keys()), start, end)
