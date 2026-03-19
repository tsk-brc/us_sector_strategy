"""Smoke tests for evaluation.metrics (no network calls)."""

import numpy as np
import pandas as pd
import pytest

from us_sector_strategy.evaluation.metrics import (
    sharpe_ratio,
    max_drawdown,
    hit_rate,
    information_coefficient,
    strategy_report,
)


def make_pnl(n: int = 252, seed: int = 42) -> pd.Series:
    rng = np.random.default_rng(seed)
    return pd.Series(rng.normal(0.001, 0.01, n))


def test_sharpe_positive_drift():
    pnl = pd.Series([0.001] * 252)
    sr = sharpe_ratio(pnl)
    assert sr > 0


def test_max_drawdown_flat():
    pnl = pd.Series([0.0] * 100)
    assert max_drawdown(pnl) == 0.0


def test_max_drawdown_negative():
    pnl = pd.Series([0.01, -0.05, 0.02])
    mdd = max_drawdown(pnl)
    assert mdd < 0


def test_hit_rate_range():
    pnl = make_pnl()
    hr = hit_rate(pnl)
    assert 0.0 <= hr <= 1.0


def test_information_coefficient_shape():
    rng = np.random.default_rng(0)
    dates = pd.date_range("2020-01-02", periods=50, freq="B")
    tickers = ["A", "B", "C", "D", "E"]
    pred = pd.DataFrame(rng.normal(size=(50, 5)), index=dates, columns=tickers)
    actual = pd.DataFrame(rng.normal(size=(50, 5)), index=dates, columns=tickers)
    ic = information_coefficient(pred, actual)
    assert len(ic) == 50


def test_strategy_report_keys():
    pnl = make_pnl()
    report = strategy_report(pnl)
    for key in ("sharpe_ratio", "max_drawdown", "hit_rate", "annualized_return"):
        assert key in report
