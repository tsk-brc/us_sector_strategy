"""Preprocessing: timezone alignment, return calculation, and cleaning.

Key alignment rule
------------------
NYSE closes at ~21:00 UTC (16:00 ET), which is 06:00 JST *next* calendar day.
TSE opens at 00:00 UTC (09:00 JST).

For a given TSE trading day T:
  - The *prior* US trading day's close return is used as the signal.
  - The target is the TSE open-to-close return on day T.

Both price series are daily with timezone-naive dates (exchange local dates).
We align them by:
  1. Computing US close-to-close return for date d  →  signal[d]
  2. Shifting signal forward by 1 business day       →  signal is available for JP date d+1
  3. Computing JP open-to-close return for date d+1  →  target[d+1]
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _extract_field(df: pd.DataFrame, field: str) -> pd.DataFrame:
    """Extract a single field from a (field, ticker) MultiIndex DataFrame."""
    if isinstance(df.columns, pd.MultiIndex):
        return df[field].copy()
    raise ValueError("Expected MultiIndex columns with (field, ticker) levels.")


def compute_close_returns(price_df: pd.DataFrame) -> pd.DataFrame:
    """Compute daily close-to-close log returns.

    Parameters
    ----------
    price_df:
        Raw OHLCV DataFrame with MultiIndex columns (field, ticker).

    Returns
    -------
    DataFrame of shape (dates, tickers) with log returns.
    """
    close = _extract_field(price_df, "Close")
    return np.log(close / close.shift(1))


def compute_open_to_close_returns(price_df: pd.DataFrame) -> pd.DataFrame:
    """Compute open-to-close log returns.

    Parameters
    ----------
    price_df:
        Raw OHLCV DataFrame with MultiIndex columns (field, ticker).

    Returns
    -------
    DataFrame of shape (dates, tickers).
    """
    open_ = _extract_field(price_df, "Open")
    close = _extract_field(price_df, "Close")
    return np.log(close / open_)


def align_signal_and_target(
    us_returns: pd.DataFrame,
    jp_oc_returns: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Align US signal (t) with JP target (t+1 open-to-close).

    The US return on date *d* is the signal observable after NYSE close.
    The corresponding JP trade is executed on the *next* JP business day.

    Returns
    -------
    X : pd.DataFrame
        US sector returns aligned to JP trading dates (signal).
    y : pd.DataFrame
        JP open-to-close returns (target).
    """
    # Shift US returns forward by 1 day so that US[d] lines up with JP[d+1]
    us_shifted = us_returns.shift(1)

    # Inner-join on date index (only days both markets are open)
    common_dates = us_shifted.index.intersection(jp_oc_returns.index)
    X = us_shifted.loc[common_dates].dropna(how="all")
    y = jp_oc_returns.loc[common_dates].dropna(how="all")

    # Drop tickers that are entirely NaN (e.g. delisted ETFs missed at download)
    X = X.dropna(axis=1, how="all")
    y = y.dropna(axis=1, how="all")

    # Keep only rows where both X and y are fully available
    valid = X.notna().all(axis=1) & y.notna().all(axis=1)
    return X.loc[valid], y.loc[valid]


def drop_low_volume_days(
    price_df: pd.DataFrame,
    volume_threshold: float = 0.1,
) -> pd.DataFrame:
    """Zero out returns on days where any ticker's volume is suspiciously low.

    Uses the rolling 20-day median volume as the reference.
    """
    volume = _extract_field(price_df, "Volume")
    median_vol = volume.rolling(20, min_periods=10).median()
    low_vol_mask = volume < median_vol * volume_threshold
    return low_vol_mask
