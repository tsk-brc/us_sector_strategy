"""Backtest engine: converts signals to positions and computes P&L.

Design
------
- **Signal** (X): feature matrix, one row per trading day.
- **Target** (y): JP open-to-close returns, one row per trading day.
- **Position sizing**: long top-k / short bottom-k sectors (equal weight
  within each leg), or a continuous score proportional to signal strength.
- **Transaction costs**: flat basis-point cost applied to gross turnover.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit


@dataclass
class BacktestConfig:
    """Parameters controlling position sizing and costs."""

    top_k: int = 3
    """Number of sectors to go long (and short) each day."""

    transaction_cost_bps: float = 5.0
    """Round-trip cost per unit of gross turnover in basis points."""

    min_train_periods: int = 252
    """Minimum number of trading days required before making predictions."""

    retrain_every: int = 63
    """Re-fit the model every N trading days (quarterly by default)."""


def rank_signal_positions(
    signal: pd.DataFrame,
    top_k: int,
) -> pd.DataFrame:
    """Convert a signal matrix to {-1, 0, +1} positions.

    Long the top-k sectors by signal; short the bottom-k.
    Equal weight within each leg so gross exposure = 1 (long) + 1 (short).
    """
    ranks = signal.rank(axis=1, ascending=False)
    n = signal.shape[1]
    positions = pd.DataFrame(0.0, index=signal.index, columns=signal.columns)
    positions[ranks <= top_k] = 1.0 / top_k
    positions[ranks > n - top_k] = -1.0 / top_k
    return positions


def compute_turnover(positions: pd.DataFrame) -> pd.Series:
    """Daily gross turnover (sum of absolute position changes)."""
    return positions.diff().abs().sum(axis=1).fillna(0.0)


def compute_pnl(
    positions: pd.DataFrame,
    returns: pd.DataFrame,
    transaction_cost_bps: float = 5.0,
) -> pd.Series:
    """Daily strategy P&L net of transaction costs.

    Parameters
    ----------
    positions:
        Positions decided at the *open* of day t (based on signal from t-1).
    returns:
        Open-to-close returns realized on day t.
    """
    gross_pnl = (positions * returns).sum(axis=1)
    cost = compute_turnover(positions) * transaction_cost_bps / 10_000
    return gross_pnl - cost


def walk_forward_backtest(
    X: pd.DataFrame,
    y: pd.DataFrame,
    config: BacktestConfig = BacktestConfig(),
    model_factory: Callable = lambda: Ridge(alpha=1.0),
) -> pd.DataFrame:
    """Walk-forward backtest with expanding training window.

    At each retraining date, fits ``model_factory()`` on all past data,
    predicts expected returns for each JP sector, converts to long/short
    positions, and records the resulting daily P&L.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix (dates × features).
    y : pd.DataFrame
        Target matrix (dates × JP sectors).
    config : BacktestConfig
        Backtest hyperparameters.
    model_factory : callable
        Zero-argument callable returning a fresh scikit-learn estimator.

    Returns
    -------
    DataFrame with columns: pnl, gross_pnl, turnover, and one column per
    JP sector for positions and predictions.
    """
    # Align X and y on their shared dates, drop any NaN rows
    common = X.index.intersection(y.index)
    X = X.loc[common].dropna()
    y = y.loc[common].loc[X.index]

    n = len(X)
    if n < config.min_train_periods:
        raise ValueError(
            f"Need at least {config.min_train_periods} periods, got {n}."
        )

    all_predictions: list[pd.DataFrame] = []
    all_positions: list[pd.DataFrame] = []

    # Identify retraining dates
    refit_dates = list(
        range(config.min_train_periods, n, config.retrain_every)
    ) + [n]

    prev_end = 0
    model = model_factory()

    for seg_start, seg_end in zip(refit_dates[:-1], refit_dates[1:]):
        # Train on all data up to seg_start
        X_train = X.iloc[:seg_start]
        y_train = y.iloc[:seg_start]
        model = model_factory()
        model.fit(X_train, y_train)

        # Predict on the out-of-sample segment
        X_oos = X.iloc[seg_start:seg_end]
        pred = pd.DataFrame(
            model.predict(X_oos),
            index=X_oos.index,
            columns=y.columns,
        )
        pos = rank_signal_positions(pred, config.top_k)
        all_predictions.append(pred)
        all_positions.append(pos)

    predictions = pd.concat(all_predictions)
    positions = pd.concat(all_positions)
    returns_oos = y.loc[positions.index]

    pnl = compute_pnl(positions, returns_oos, config.transaction_cost_bps)
    gross_pnl = (positions * returns_oos).sum(axis=1)
    turnover = compute_turnover(positions)

    result = pd.DataFrame(
        {"pnl": pnl, "gross_pnl": gross_pnl, "turnover": turnover}
    )
    result.index.name = "date"
    return result, positions, predictions
