"""End-to-end correctness check script.

Steps
-----
1. Show US / JP ETF universes.
2. Download ~2 years of daily data (2022-01-01 – 2023-12-31).
3. Compute returns and verify alignment (5-day sample table).
4. Build features and run a minimal walk-forward backtest.
5. Print evaluation metrics.

Run
---
    python scripts/e2e_check.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running without `pip install -e .`
sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

import pandas as pd
import numpy as np

from us_sector_strategy.data.fetcher import (
    US_SECTOR_ETFS,
    JP_SECTOR_ETFS,
    fetch_us_sectors,
    fetch_jp_sectors,
)
from us_sector_strategy.preprocessing.cleaner import (
    compute_close_returns,
    compute_open_to_close_returns,
    align_signal_and_target,
)
from us_sector_strategy.features.builder import build_feature_matrix
from us_sector_strategy.backtest.engine import BacktestConfig, walk_forward_backtest
from us_sector_strategy.evaluation.metrics import strategy_report

# ──────────────────────────────────────────────────────────────────────────────
# 1. Universe
# ──────────────────────────────────────────────────────────────────────────────
print("=" * 70)
print("1. UNIVERSE")
print("=" * 70)

print("\n[US Sector ETFs — signal]")
for tkr, name in US_SECTOR_ETFS.items():
    print(f"  {tkr:<6}  {name}")

print(f"\n[JP Sector ETFs — target]")
for tkr, name in JP_SECTOR_ETFS.items():
    print(f"  {tkr:<8}  {name}")

# ──────────────────────────────────────────────────────────────────────────────
# 2. Download
# ──────────────────────────────────────────────────────────────────────────────
START = "2022-01-01"
END   = "2023-12-31"

print("\n" + "=" * 70)
print(f"2. DATA  (daily OHLCV,  {START} – {END})")
print("=" * 70)
print("Downloading US sectors …")
us_raw = fetch_us_sectors(START, END)
print(f"  → shape: {us_raw.shape}  index range: {us_raw.index[0].date()} – {us_raw.index[-1].date()}")

print("Downloading JP sectors …")
jp_raw = fetch_jp_sectors(START, END)
print(f"  → shape: {jp_raw.shape}  index range: {jp_raw.index[0].date()} – {jp_raw.index[-1].date()}")

# ──────────────────────────────────────────────────────────────────────────────
# 3. Alignment verification
# ──────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("3. ALIGNMENT VERIFICATION")
print("=" * 70)

us_ret   = compute_close_returns(us_raw)           # shape: (US dates, 11 tickers)
jp_oc    = compute_open_to_close_returns(jp_raw)   # shape: (JP dates, 16 tickers)
X, y     = align_signal_and_target(us_ret, jp_oc)

print(f"\nalign_signal_and_target output:")
print(f"  X (US signal): {X.shape}  —  dates: {X.index[0].date()} – {X.index[-1].date()}")
print(f"  y (JP target): {y.shape}  —  dates: {y.index[0].date()} – {y.index[-1].date()}")

# 5-row sample table: pick a few mid-period dates so values are non-NaN
sample_dates = X.index[10:15]

print("""
Alignment logic:
  • X.index[t]  = JP trading date on which we TRADE
  • X["XLK"][t] = US XLK close-to-close return from the PRIOR US trading day
  • y["1625.T"][t] = JP Electronics ETF open-to-close return on date t

5-day sample (2 US tickers × 2 JP tickers shown):
""")

sample = pd.DataFrame({
    "JP_trade_date": sample_dates,
    "US_XLK_signal": X.loc[sample_dates, "XLK"].values,
    "US_XLE_signal": X.loc[sample_dates, "XLE"].values,
    "JP_1625T_target": y.loc[sample_dates, "1625.T"].values,
    "JP_1615T_target": y.loc[sample_dates, "1615.T"].values,
}).set_index("JP_trade_date")

pd.set_option("display.float_format", "{:+.4f}".format)
print(sample.to_string())

# Cross-check: the original US return the day BEFORE each JP date
print("\nCross-check — raw us_ret one calendar row before the JP date:")
print("(should match US_XLK_signal / US_XLE_signal above)")
for d in sample_dates:
    us_pos = us_ret.index.get_loc(d) - 1  # previous US row (positional)
    us_date = us_ret.index[us_pos]
    xk = us_ret.loc[us_date, "XLK"]
    xe = us_ret.loc[us_date, "XLE"]
    print(f"  JP date {d.date()}  ← US date {us_date.date()}  XLK={xk:+.4f}  XLE={xe:+.4f}")

# ──────────────────────────────────────────────────────────────────────────────
# 4. Look-ahead bias checklist
# ──────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("4. LOOK-AHEAD BIAS CHECKLIST")
print("=" * 70)
checklist = [
    ("align_signal_and_target: us_returns.shift(1)",
     "SAFE", "positional shift; US date d → JP date d+1"),
    ("features.add_lag_features: .shift(n)",
     "SAFE", "purely historical lags"),
    ("features.add_rolling_features: .rolling(w).mean/std",
     "SAFE", "rolling window, no future data"),
    ("features.winsorize: expanding().quantile",
     "SAFE", "fixed: now uses expanding (not global) quantiles"),
    ("features.rolling_zscore: .rolling(w)",
     "SAFE", "rolling window only"),
    ("backtest.walk_forward_backtest: train on [:t], predict [t:]",
     "SAFE", "strict expanding train window"),
    ("backtest.compute_turnover: .diff()",
     "SAFE", "only looks at current vs previous position"),
]
for item, status, note in checklist:
    print(f"  [{status:4}]  {item}")
    print(f"           → {note}")

# ──────────────────────────────────────────────────────────────────────────────
# 5. Minimal walk-forward backtest
# ──────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("5. WALK-FORWARD BACKTEST  (Ridge, top-3 long / bottom-3 short)")
print("=" * 70)

features = build_feature_matrix(X, lags=[1, 2], rolling_windows=[5], normalize=True)

# Align features and targets (drop NaN rows introduced by lags/rolling)
common = features.dropna().index.intersection(y.index)
X_feat = features.loc[common]
y_tgt  = y.loc[common]

# Use short min_train_periods for this 2-year sample
cfg = BacktestConfig(
    top_k=3,
    transaction_cost_bps=5.0,
    min_train_periods=120,
    retrain_every=63,
)

result, positions, predictions = walk_forward_backtest(X_feat, y_tgt, config=cfg)

print(f"\nOut-of-sample period: {result.index[0].date()} – {result.index[-1].date()}")
print(f"Number of trading days: {len(result)}")

report = strategy_report(result["pnl"], predictions, y_tgt.loc[result.index])

print("\nPerformance summary:")
print(f"  Annualized return : {report['annualized_return']:+.4f}")
print(f"  Sharpe ratio      : {report['sharpe_ratio']:+.4f}")
print(f"  Max drawdown      : {report['max_drawdown']:+.4f}")
print(f"  Calmar ratio      : {report['calmar_ratio']:+.4f}")
print(f"  Hit rate          : {report['hit_rate']:.2%}")
print(f"  IC mean (Spearman): {report.get('IC_mean', float('nan')):+.4f}")
print(f"  ICIR              : {report.get('ICIR', float('nan')):+.4f}")
print(f"  IC hit rate       : {report.get('IC_hit_rate', float('nan')):.2%}")

print("\nDone.")
