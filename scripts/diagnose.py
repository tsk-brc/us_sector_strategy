"""Diagnose why IC is positive but Sharpe is negative.

Sections
--------
1. Baseline P&L decomposition (Ridge, k=3): long/short, pre/post-cost,
   monthly, sector attribution.
2. k sensitivity: k=1..5 with Ridge.
3. Model comparison: OLS, Ridge, Lasso, ElasticNet, NaiveMarket (no ML).
4. Bottleneck summary.

Usage
-----
    python scripts/diagnose.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge

from us_sector_strategy.backtest.engine import (
    BacktestConfig,
    compute_pnl,
    compute_turnover,
    rank_signal_positions,
    walk_forward_backtest,
)
from us_sector_strategy.data.fetcher import fetch_jp_sectors, fetch_us_sectors
from us_sector_strategy.evaluation.metrics import (
    annualized_return,
    hit_rate,
    ic_summary,
    information_coefficient,
    max_drawdown,
    sharpe_ratio,
)
from us_sector_strategy.features.builder import build_feature_matrix
from us_sector_strategy.preprocessing.cleaner import (
    align_signal_and_target,
    compute_close_returns,
    compute_open_to_close_returns,
)

RESULTS_DIR = Path(__file__).parents[1] / "results"
RESULTS_DIR.mkdir(exist_ok=True)
CACHE_DIR = Path(__file__).parents[1] / "data" / "raw"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

START = "2019-01-01"
END = "2023-12-31"
COST_BPS = 5.0
MIN_TRAIN = 252
RETRAIN = 63

# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def sep(title: str, width: int = 70) -> None:
    print("\n" + "=" * width)
    print(title)
    print("=" * width)


def perf_row(
    pnl: pd.Series,
    gross_pnl: pd.Series | None = None,
    avg_turnover: float | None = None,
    predictions: pd.DataFrame | None = None,
    actuals: pd.DataFrame | None = None,
    label: str = "",
) -> dict:
    row: dict = {
        "label": label,
        "ann_ret": annualized_return(pnl),
        "sharpe": sharpe_ratio(pnl),
        "max_dd": max_drawdown(pnl),
        "hit_%": hit_rate(pnl) * 100,
        "n_days": len(pnl),
    }
    if gross_pnl is not None:
        row["gross_sharpe"] = sharpe_ratio(gross_pnl)
    if avg_turnover is not None:
        row["avg_turnover"] = avg_turnover
    if predictions is not None and actuals is not None:
        ic = information_coefficient(predictions, actuals)
        row.update(ic_summary(ic))
    return row


def print_table(df: pd.DataFrame, float_fmt: str = "{:+.4f}") -> None:
    """Pretty-print a DataFrame with float formatting."""
    formatters = {
        c: (lambda x, f=float_fmt: f.format(x) if isinstance(x, float) else str(x))
        for c in df.select_dtypes("float").columns
    }
    print(df.to_string(formatters=formatters, index=True))


# ──────────────────────────────────────────────────────────────────────────────
# 0. Data
# ──────────────────────────────────────────────────────────────────────────────

sep("0. DATA LOADING")

us_cache = CACHE_DIR / f"us_{START[:4]}_{END[:4]}.parquet"
jp_cache = CACHE_DIR / f"jp_{START[:4]}_{END[:4]}.parquet"

if us_cache.exists():
    print("Loading US data from cache …")
    us_raw = pd.read_parquet(us_cache)
else:
    print("Downloading US data …")
    us_raw = fetch_us_sectors(START, END)
    us_raw.to_parquet(us_cache)

if jp_cache.exists():
    print("Loading JP data from cache …")
    jp_raw = pd.read_parquet(jp_cache)
else:
    print("Downloading JP data …")
    jp_raw = fetch_jp_sectors(START, END)
    jp_raw.to_parquet(jp_cache)

print(f"US: {us_raw.shape}, JP: {jp_raw.shape}")

us_ret = compute_close_returns(us_raw)
jp_oc = compute_open_to_close_returns(jp_raw)
X_raw, y = align_signal_and_target(us_ret, jp_oc)

# Feature matrix (lag1,2 + rolling 5-day mean/std)
features = build_feature_matrix(X_raw, lags=[1, 2], rolling_windows=[5], normalize=True)
common = features.dropna().index.intersection(y.index)
X = features.loc[common]
y = y.loc[common]

print(f"After alignment & feature build: X={X.shape}, y={y.shape}")
print(f"OOS starts ~{X.index[MIN_TRAIN]:%Y-%m-%d} (min_train={MIN_TRAIN})")

# ──────────────────────────────────────────────────────────────────────────────
# 1. Baseline P&L decomposition: Ridge, k=3
# ──────────────────────────────────────────────────────────────────────────────

sep("1. BASELINE P&L DECOMPOSITION  (Ridge α=1, k=3)")

cfg = BacktestConfig(
    top_k=3, transaction_cost_bps=COST_BPS,
    min_train_periods=MIN_TRAIN, retrain_every=RETRAIN,
)
result, positions, predictions = walk_forward_backtest(
    X, y, config=cfg, model_factory=lambda: Ridge(alpha=1.0)
)
returns_oos = y.loc[positions.index]

# --- long / short decomposition ---
long_pos = positions.clip(lower=0)
short_pos = positions.clip(upper=0)

long_gross = (long_pos * returns_oos).sum(axis=1)
short_gross = (short_pos * returns_oos).sum(axis=1)
ls_gross = long_gross + short_gross

long_cost = long_pos.diff().abs().sum(axis=1).fillna(0) * COST_BPS / 10_000
short_cost = short_pos.diff().abs().sum(axis=1).fillna(0) * COST_BPS / 10_000
long_net = long_gross - long_cost
short_net = short_gross - short_cost
ls_net = long_net + short_net

avg_turn = compute_turnover(positions).mean()

print(f"\nAverage daily gross turnover: {avg_turn:.4f}  "
      f"({avg_turn * COST_BPS / 10_000 * 252 * 100:.2f} bps/yr in cost)")

rows = [
    perf_row(long_gross,  label="Long  gross"),
    perf_row(short_gross, label="Short gross"),
    perf_row(ls_gross,    label="L/S   gross"),
    perf_row(long_net,    label="Long  net"),
    perf_row(short_net,   label="Short net"),
    perf_row(ls_net,      label="L/S   net"),
]
decomp = pd.DataFrame(rows).set_index("label")[["ann_ret", "sharpe", "max_dd", "hit_%"]]
print("\n[Long / Short / LS decomposition]")
print_table(decomp)

# --- monthly P&L ---
monthly_ls_net = ls_net.resample("M").sum()
monthly_long = long_net.resample("M").sum()
monthly_short = short_net.resample("M").sum()

monthly_df = pd.DataFrame({
    "long_net": monthly_long,
    "short_net": monthly_short,
    "ls_net": monthly_ls_net,
})
monthly_df.index = monthly_df.index.strftime("%Y-%m")

print("\n[Monthly P&L  (net, 5 best / 5 worst by L/S)]")
by_ls = monthly_df.sort_values("ls_net")
print("  WORST 5:")
print_table(by_ls.head(5))
print("  BEST 5:")
print_table(by_ls.tail(5))

# --- sector attribution ---
sector_contrib = (positions * returns_oos).mean() * 252  # annualized mean contribution
sector_contrib = sector_contrib.sort_values()

print("\n[Sector attribution — annualised mean daily contribution]")
print("  Bottom 5 (drag):")
print(sector_contrib.head(5).to_string(float_format="{:+.4f}".format))
print("  Top 5 (boost):")
print(sector_contrib.tail(5).to_string(float_format="{:+.4f}".format))

# ──────────────────────────────────────────────────────────────────────────────
# 2. k sensitivity: k = 1 .. 5, Ridge
# ──────────────────────────────────────────────────────────────────────────────

sep("2. k SENSITIVITY  (Ridge α=1)")

k_rows = []
for k in [1, 2, 3, 4, 5]:
    cfg_k = BacktestConfig(
        top_k=k, transaction_cost_bps=COST_BPS,
        min_train_periods=MIN_TRAIN, retrain_every=RETRAIN,
    )
    res_k, pos_k, pred_k = walk_forward_backtest(
        X, y, config=cfg_k, model_factory=lambda: Ridge(alpha=1.0)
    )
    ret_k = y.loc[pos_k.index]
    gross_k = (pos_k * ret_k).sum(axis=1)
    turn_k = compute_turnover(pos_k).mean()
    ic_k = information_coefficient(pred_k, ret_k)

    row = {
        "k": k,
        "ann_ret": annualized_return(res_k["pnl"]),
        "sharpe_net": sharpe_ratio(res_k["pnl"]),
        "sharpe_gross": sharpe_ratio(gross_k),
        "max_dd": max_drawdown(res_k["pnl"]),
        "hit_%": hit_rate(res_k["pnl"]) * 100,
        "avg_turn": turn_k,
        "cost_drag": turn_k * COST_BPS / 10_000 * 252,
        "IC_mean": ic_k.mean(),
        "ICIR": ic_k.mean() / ic_k.std() if ic_k.std() != 0 else np.nan,
    }
    k_rows.append(row)
    print(f"  k={k} done")

k_df = pd.DataFrame(k_rows).set_index("k")
print("\n[k sensitivity summary]")
print_table(k_df)

k_df.to_csv(RESULTS_DIR / "k_sensitivity.csv", float_format="%.4f")
print(f"\nSaved → results/k_sensitivity.csv")

# ──────────────────────────────────────────────────────────────────────────────
# 3. Model comparison  (k=3 for all)
# ──────────────────────────────────────────────────────────────────────────────

sep("3. MODEL COMPARISON  (k=3, cost=5bps)")


class NaiveMarket(BaseEstimator):
    """No-ML baseline: predict each JP sector = mean of US returns.

    rank_signal_positions receives identical predictions for all JP sectors,
    so long/short assignments are determined by the tie-breaking rule (stable
    sort order, i.e. column order).  This approximates a pure US market-
    direction signal applied uniformly across JP sectors.
    """

    def fit(self, X, y):
        self.n_out_ = y.shape[1]
        return self

    def predict(self, X):
        # shape: (n, n_out) — all columns equal to mean US return
        signal = np.asarray(X).mean(axis=1, keepdims=True)
        return np.tile(signal, (1, self.n_out_))


class NaivePersistence(BaseEstimator):
    """No-ML: directly use (mean-normalised) US sector returns as JP signal.

    Projects 11 US features → 15 JP targets via OLS on the training set,
    but with a fixed identity-like weight (no alpha, no bias) —
    uses the average pairwise correlation as proxy weights.
    """

    def fit(self, X, y):
        Xv = np.asarray(X)
        yv = np.asarray(y)
        # Correlation matrix (11, 15): how much each US sector correlates with JP
        n_x = Xv.shape[1]
        n_y = yv.shape[1]
        corr = np.corrcoef(np.hstack([Xv, yv]).T)[:n_x, n_x:]  # (11, 15)
        self.W_ = corr
        return self

    def predict(self, X):
        return np.asarray(X) @ self.W_


model_specs = [
    ("OLS",         lambda: LinearRegression()),
    ("Ridge",       lambda: Ridge(alpha=1.0)),
    ("Lasso",       lambda: Lasso(alpha=0.001, max_iter=5000)),
    ("ElasticNet",  lambda: ElasticNet(alpha=0.001, l1_ratio=0.5, max_iter=5000)),
    ("NaiveCorrW",  lambda: NaivePersistence()),
    ("NaiveMarket", lambda: NaiveMarket()),
]

cfg3 = BacktestConfig(
    top_k=3, transaction_cost_bps=COST_BPS,
    min_train_periods=MIN_TRAIN, retrain_every=RETRAIN,
)

model_rows = []
for name, factory in model_specs:
    res_m, pos_m, pred_m = walk_forward_backtest(X, y, config=cfg3, model_factory=factory)
    ret_m = y.loc[pos_m.index]
    gross_m = (pos_m * ret_m).sum(axis=1)
    turn_m = compute_turnover(pos_m).mean()
    ic_m = information_coefficient(pred_m, ret_m)

    row = {
        "model": name,
        "ann_ret": annualized_return(res_m["pnl"]),
        "sharpe_net": sharpe_ratio(res_m["pnl"]),
        "sharpe_gross": sharpe_ratio(gross_m),
        "max_dd": max_drawdown(res_m["pnl"]),
        "hit_%": hit_rate(res_m["pnl"]) * 100,
        "avg_turn": turn_m,
        "cost_drag_ann": turn_m * COST_BPS / 10_000 * 252,
        "IC_mean": ic_m.mean(),
        "ICIR": ic_m.mean() / ic_m.std() if ic_m.std() != 0 else np.nan,
    }
    model_rows.append(row)
    print(f"  {name} done")

model_df = pd.DataFrame(model_rows).set_index("model")
print("\n[Model comparison summary]")
print_table(model_df)

model_df.to_csv(RESULTS_DIR / "model_comparison.csv", float_format="%.4f")
print(f"\nSaved → results/model_comparison.csv")

# ──────────────────────────────────────────────────────────────────────────────
# 4. Bottleneck analysis
# ──────────────────────────────────────────────────────────────────────────────

sep("4. BOTTLENECK ANALYSIS")

# Use Ridge k=3 numbers from section 1
gross_sharpe_ls = sharpe_ratio(ls_gross)
net_sharpe_ls   = sharpe_ratio(ls_net)
ann_cost        = avg_turn * COST_BPS / 10_000 * 252
long_sharpe_g   = sharpe_ratio(long_gross)
short_sharpe_g  = sharpe_ratio(short_gross)
best_k          = k_df["sharpe_net"].idxmax()
best_k_sharpe   = k_df["sharpe_net"].max()
best_model      = model_df["sharpe_net"].idxmax()
best_model_sh   = model_df["sharpe_net"].max()

cost_impact     = gross_sharpe_ls - net_sharpe_ls
short_drag      = short_sharpe_g  # negative = short side hurts
long_signal     = long_sharpe_g   # positive = long side has alpha

print(f"""
┌─────────────────────────────────────────────────────────────────┐
│  FINDING 1 — Transaction cost drag                              │
│  Gross Sharpe (L/S): {gross_sharpe_ls:+.3f}                          │
│  Net  Sharpe (L/S):  {net_sharpe_ls:+.3f}                          │
│  Cost impact:        {cost_impact:+.3f}  Sharpe units              │
│  Annualised cost:    {ann_cost*100:.2f} bps/yr                     │
│  Verdict: {"HIGH — cost eats most/all of gross alpha" if abs(cost_impact) > 0.5 else "MODERATE — cost is not the main culprit"}         │
├─────────────────────────────────────────────────────────────────┤
│  FINDING 2 — Long vs Short contribution                         │
│  Long-leg gross Sharpe:  {long_sharpe_g:+.3f}                       │
│  Short-leg gross Sharpe: {short_sharpe_g:+.3f}                       │
│  Verdict: {"SHORT SIDE IS HURTING — upward JP drift / difficulty shorting ETFs" if short_sharpe_g < -0.3 else "Both legs roughly symmetric"}
├─────────────────────────────────────────────────────────────────┤
│  FINDING 3 — Optimal k                                          │
│  Best k by net Sharpe: k={best_k}  (Sharpe={best_k_sharpe:+.3f})        │
│  Verdict: smaller k = more concentrated signal, less diversification │
├─────────────────────────────────────────────────────────────────┤
│  FINDING 4 — Model capacity                                     │
│  Best model by net Sharpe: {best_model:<12} (Sharpe={best_model_sh:+.3f})    │
│  Verdict: {"Linear models are similar → alpha is weak, not model-limited" if abs(model_df["sharpe_net"].std()) < 0.2 else "Model choice matters — try more expressive models"}   │
└─────────────────────────────────────────────────────────────────┘
""")

# Rank the 4 hypotheses
hypotheses = {
    "Transaction costs (turnover too high)": abs(cost_impact),
    "Short-side structural bias (JP drift up)": max(0.0, -short_sharpe_g),
    "IC too small to overcome noise": 1.0 - k_df["IC_mean"].mean() / 0.05,  # relative to 5% IC threshold
    "Model limited (OLS ≈ Ridge ≈ Lasso)": 1.0 - model_df["sharpe_net"].std(),
}
ranked = sorted(hypotheses.items(), key=lambda x: x[1], reverse=True)

print("Ranked hypotheses (most likely bottleneck → least):")
for i, (h, score) in enumerate(ranked, 1):
    print(f"  {i}. {h}")

print("""
Recommendations:
  • Reduce turnover: hold positions for 2-3 days before rebalancing (retrain_every ↑)
  • Drop short leg: run long-only version if JP market has persistent upward drift
  • Use sector ETFs with better liquidity / lower actual spread (cost_bps may be underestimated)
  • Explore longer-horizon targets (next-day close-to-close instead of open-to-close)
  • Add overnight gap (JP close-to-open) as a separate signal
""")

print("Done.")
