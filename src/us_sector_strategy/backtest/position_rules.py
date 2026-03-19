"""Position management rules that reduce turnover while preserving signal.

Three independent axes:
  1. hold_days_positions    — rebalance every N days, hold otherwise
  2. buffer_zone_positions  — hysteresis entry/exit to filter noise
  3. apply_direction_filter — long-only, short-only, L/S, market-neutral

These can be composed: e.g. buffer first, then apply a hold period on top.
All functions take a `predictions` DataFrame (model output) and return a
`positions` DataFrame of the same shape.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from us_sector_strategy.backtest.engine import rank_signal_positions


# ──────────────────────────────────────────────────────────────────────────────
# 1. hold_days
# ──────────────────────────────────────────────────────────────────────────────

def hold_days_positions(
    predictions: pd.DataFrame,
    top_k: int,
    hold_days: int,
) -> pd.DataFrame:
    """Rebalance every hold_days trading days; hold positions in between.

    Predictions are generated daily, but positions are only revised on
    rebalancing days (indices 0, hold_days, 2·hold_days, …).

    Parameters
    ----------
    predictions:
        Raw model output (dates × JP sectors).
    top_k:
        Number of sectors to go long/short on each rebalancing day.
    hold_days:
        Trading days between rebalances.  hold_days=1 is identical to
        calling rank_signal_positions directly.
    """
    if hold_days <= 1:
        return rank_signal_positions(predictions, top_k)

    full_pos = rank_signal_positions(predictions, top_k)
    result = pd.DataFrame(0.0, index=predictions.index, columns=predictions.columns)
    last_pos = pd.Series(0.0, index=predictions.columns)

    for i in range(len(predictions)):
        if i % hold_days == 0:
            last_pos = full_pos.iloc[i].copy()
        result.iloc[i] = last_pos

    return result


# ──────────────────────────────────────────────────────────────────────────────
# 2. buffer zone
# ──────────────────────────────────────────────────────────────────────────────

def buffer_zone_positions(
    predictions: pd.DataFrame,
    entry_k: int = 2,
    buffer_k: int = 5,
) -> pd.DataFrame:
    """Hysteresis buffer zone to suppress noise-driven rebalancing.

    Rules
    -----
    Long entry   : currently flat AND rank (desc.) ≤ entry_k
    Long hold    : currently long AND rank ≤ buffer_k
    Long exit    : rank > buffer_k
    Short (symmetric, ranks by ascending predicted return)

    Weights
    -------
    Long entry weight  = 1 / n_long_active   (always sums to 1.0 or less)
    Short entry weight = −1 / n_short_active

    The active counts are recalculated each day after all entry/exit
    decisions, so gross exposure is bounded by 1.0 per leg.

    Parameters
    ----------
    predictions : pd.DataFrame  (dates × JP sectors)
    entry_k     : rank threshold to initiate a new position
    buffer_k    : rank threshold to maintain an existing position
    """
    n_sectors = predictions.shape[1]
    result = pd.DataFrame(0.0, index=predictions.index, columns=predictions.columns)

    # Binary flags: True if we currently hold the sector long / short
    long_flags = pd.Series(False, index=predictions.columns)
    short_flags = pd.Series(False, index=predictions.columns)

    for i, date in enumerate(predictions.index):
        scores = predictions.iloc[i]
        rank_long  = scores.rank(ascending=False, method="first")   # 1 = best
        rank_short = scores.rank(ascending=True,  method="first")   # 1 = worst

        # --- exit decisions (before entry, so we can enter freed slots) ---
        long_flags[long_flags & (rank_long > buffer_k)] = False
        short_flags[short_flags & (rank_short > buffer_k)] = False

        # --- entry decisions ---
        flat = ~long_flags & ~short_flags
        long_flags[flat & (rank_long <= entry_k)] = True
        short_flags[flat & (rank_short <= entry_k)] = True

        # --- compute weights (equal within each leg, gross ≤ 1) ---
        n_long  = long_flags.sum()
        n_short = short_flags.sum()

        pos = pd.Series(0.0, index=predictions.columns)
        if n_long > 0:
            pos[long_flags]  =  1.0 / n_long
        if n_short > 0:
            pos[short_flags] = -1.0 / n_short

        result.iloc[i] = pos

    return result


# ──────────────────────────────────────────────────────────────────────────────
# 3. direction filter
# ──────────────────────────────────────────────────────────────────────────────

def apply_direction_filter(
    positions: pd.DataFrame,
    mode: str,
) -> pd.DataFrame:
    """Apply a directional constraint to a positions DataFrame.

    Parameters
    ----------
    positions : pd.DataFrame  (dates × sectors)
    mode :
        "long_short"     — no change (both legs kept)
        "long_only"      — clip negative positions to 0
        "short_only"     — clip positive positions to 0
        "market_neutral" — subtract per-row mean to achieve dollar-neutrality;
                           approximates adding a short hedge equal to net long
    """
    if mode == "long_short":
        return positions.copy()
    elif mode == "long_only":
        pos = positions.clip(lower=0)
        # Renormalise so long leg ≈ fully invested
        row_sum = pos.sum(axis=1).replace(0, np.nan)
        return pos.div(row_sum, axis=0).fillna(0)
    elif mode == "short_only":
        pos = positions.clip(upper=0)
        row_sum = pos.sum(axis=1).abs().replace(0, np.nan)
        return pos.div(row_sum, axis=0).fillna(0)
    elif mode == "market_neutral":
        # Dollar-neutral: subtract net exposure / n_sectors from each position
        n = positions.shape[1]
        net = positions.sum(axis=1) / n
        return positions.subtract(net, axis=0)
    else:
        raise ValueError(f"Unknown direction mode: {mode!r}")
