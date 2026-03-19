"""Feature engineering on top of preprocessed returns.

All features are constructed so that they are observable *before* the JP
open on date t (i.e. they use information up to and including US close on t-1).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_lag_features(returns: pd.DataFrame, lags: list[int] = [1, 2, 3, 5]) -> pd.DataFrame:
    """Append lagged return columns.

    Column naming: ``{ticker}_lag{n}``.
    """
    frames = [returns]
    for lag in lags:
        lagged = returns.shift(lag).rename(columns=lambda c: f"{c}_lag{lag}")
        frames.append(lagged)
    return pd.concat(frames, axis=1)


def add_rolling_features(
    returns: pd.DataFrame,
    windows: list[int] = [5, 10, 20],
) -> pd.DataFrame:
    """Append rolling mean and rolling std features.

    Column naming: ``{ticker}_mean{w}``, ``{ticker}_std{w}``.
    """
    frames = [returns]
    for w in windows:
        roll_mean = returns.rolling(w).mean().rename(columns=lambda c: f"{c}_mean{w}")
        roll_std = returns.rolling(w).std().rename(columns=lambda c: f"{c}_std{w}")
        frames.extend([roll_mean, roll_std])
    return pd.concat(frames, axis=1)


def cross_sectional_rank(returns: pd.DataFrame) -> pd.DataFrame:
    """Convert raw returns to cross-sectional percentile ranks per row.

    Ranks are in [0, 1]. Useful for reducing outlier sensitivity.
    """
    return returns.rank(axis=1, pct=True)


def winsorize(
    df: pd.DataFrame,
    lower: float = 0.01,
    upper: float = 0.99,
    min_periods: int = 60,
) -> pd.DataFrame:
    """Clip each column using expanding-window quantiles (no look-ahead bias).

    Uses an expanding window so that the clip boundary at row t is computed
    only from rows 0..t-1, making it safe to call on the full dataset before
    the walk-forward split.
    """
    result = df.copy()
    for col in df.columns:
        lo = df[col].expanding(min_periods=min_periods).quantile(lower)
        hi = df[col].expanding(min_periods=min_periods).quantile(upper)
        result[col] = df[col].clip(lower=lo, upper=hi)
    return result


def rolling_zscore(df: pd.DataFrame, window: int = 60) -> pd.DataFrame:
    """Normalize each column by its rolling mean and std (z-score)."""
    mu = df.rolling(window, min_periods=window // 2).mean()
    sigma = df.rolling(window, min_periods=window // 2).std()
    return (df - mu) / sigma.replace(0, np.nan)


def build_feature_matrix(
    us_returns: pd.DataFrame,
    *,
    lags: list[int] = [1, 2, 3, 5],
    rolling_windows: list[int] = [5, 10, 20],
    normalize: bool = True,
    use_rank: bool = False,
) -> pd.DataFrame:
    """One-shot feature construction pipeline.

    Parameters
    ----------
    us_returns:
        Already-shifted US sector returns (signal aligned to JP dates).
    lags:
        Which lag returns to include as additional features.
    rolling_windows:
        Window sizes for rolling mean/std features.
    normalize:
        Apply rolling z-score normalization.
    use_rank:
        Replace raw returns with cross-sectional percentile ranks before
        building lag/rolling features.

    Returns
    -------
    Feature DataFrame (dates × features).  Rows with NaN are kept; callers
    should drop them before training.
    """
    base = us_returns.copy()
    if use_rank:
        base = cross_sectional_rank(base)

    features = add_lag_features(base, lags=lags)
    features = add_rolling_features(features, windows=rolling_windows)
    features = winsorize(features)

    if normalize:
        features = rolling_zscore(features)

    return features
