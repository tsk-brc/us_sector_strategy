"""Evaluation metrics for strategy P&L and signal quality."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

# ---------------------------------------------------------------------------
# P&L / portfolio metrics
# ---------------------------------------------------------------------------


def sharpe_ratio(pnl: pd.Series, periods_per_year: int = 252) -> float:
    """Annualized Sharpe ratio (assumes zero risk-free rate)."""
    if pnl.std() == 0:
        return np.nan
    return (pnl.mean() / pnl.std()) * np.sqrt(periods_per_year)


def max_drawdown(pnl: pd.Series) -> float:
    """Maximum drawdown as a negative fraction of peak cumulative P&L."""
    cum = pnl.cumsum()
    rolling_max = cum.cummax()
    drawdown = cum - rolling_max
    return float(drawdown.min())


def calmar_ratio(pnl: pd.Series, periods_per_year: int = 252) -> float:
    """Annualized return divided by absolute max drawdown."""
    ann_return = pnl.mean() * periods_per_year
    mdd = abs(max_drawdown(pnl))
    if mdd == 0:
        return np.nan
    return ann_return / mdd


def hit_rate(pnl: pd.Series) -> float:
    """Fraction of days with positive P&L."""
    return (pnl > 0).mean()


def annualized_return(pnl: pd.Series, periods_per_year: int = 252) -> float:
    """Simple annualized return (sum / years)."""
    years = len(pnl) / periods_per_year
    return pnl.sum() / years


# ---------------------------------------------------------------------------
# Signal quality metrics
# ---------------------------------------------------------------------------


def information_coefficient(
    predictions: pd.DataFrame,
    actuals: pd.DataFrame,
    method: str = "spearman",
) -> pd.Series:
    """Per-date rank (or Pearson) correlation between predictions and actuals.

    Parameters
    ----------
    predictions, actuals:
        DataFrames with shape (dates × sectors).
    method:
        ``"spearman"`` (rank IC, default) or ``"pearson"``.

    Returns
    -------
    Series of daily IC values indexed by date.
    """
    common = predictions.index.intersection(actuals.index)
    pred = predictions.loc[common]
    act = actuals.loc[common]

    ics = []
    for date in common:
        p = pred.loc[date]
        a = act.loc[date]
        mask = p.notna() & a.notna()
        if mask.sum() < 3:
            ics.append(np.nan)
            continue
        if method == "spearman":
            ic, _ = stats.spearmanr(p[mask], a[mask])
        else:
            ic, _ = stats.pearsonr(p[mask], a[mask])
        ics.append(ic)

    return pd.Series(ics, index=common, name="IC")


def ic_summary(ic_series: pd.Series) -> dict[str, float]:
    """Summarize IC series: mean, std, ICIR, hit rate."""
    clean = ic_series.dropna()
    return {
        "IC_mean": clean.mean(),
        "IC_std": clean.std(),
        "ICIR": clean.mean() / clean.std() if clean.std() != 0 else np.nan,
        "IC_hit_rate": (clean > 0).mean(),
        "n_observations": len(clean),
    }


# ---------------------------------------------------------------------------
# Full report
# ---------------------------------------------------------------------------


def strategy_report(
    pnl: pd.Series,
    predictions: pd.DataFrame | None = None,
    actuals: pd.DataFrame | None = None,
) -> dict[str, float]:
    """Compute a standard set of performance statistics.

    Returns a flat dict suitable for display or logging.
    """
    report: dict[str, float] = {
        "annualized_return": annualized_return(pnl),
        "sharpe_ratio": sharpe_ratio(pnl),
        "max_drawdown": max_drawdown(pnl),
        "calmar_ratio": calmar_ratio(pnl),
        "hit_rate": hit_rate(pnl),
        "total_pnl": pnl.sum(),
        "n_days": len(pnl),
    }
    if predictions is not None and actuals is not None:
        ic = information_coefficient(predictions, actuals)
        report.update(ic_summary(ic))
    return report
