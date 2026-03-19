"""Long-only strategy optimization.

No short positions. Weekly rebalance. Conservative costs. Benchmark comparison.

Usage
-----
    python scripts/longonly_optimize.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.stats import linregress
from sklearn.linear_model import ElasticNet, LinearRegression, Ridge

from us_sector_strategy.backtest.engine import (
    BacktestConfig,
    compute_turnover,
    walk_forward_backtest,
)
from us_sector_strategy.backtest.position_rules import (
    apply_direction_filter,
    buffer_zone_positions,
    hold_days_positions,
)
from us_sector_strategy.evaluation.metrics import (
    annualized_return,
    hit_rate,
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
CACHE_DIR   = Path(__file__).parents[1] / "data" / "raw"
START, END  = "2019-01-01", "2023-12-31"
MIN_TRAIN   = 252
RETRAIN     = 63

# Conservative cost: one-way spread + one-way slippage (no borrow for long-only)
SPREAD_1WAY_BPS    = 20   # bps
SLIPPAGE_1WAY_BPS  = 10   # bps
TOTAL_ONEWAY_BPS   = SPREAD_1WAY_BPS + SLIPPAGE_1WAY_BPS  # 30 bps / unit of turnover


def sep(title: str, w: int = 72) -> None:
    print(f"\n{'=' * w}\n{title}\n{'=' * w}")


# ──────────────────────────────────────────────────────────────────────────────
# Cost & metrics helpers
# ──────────────────────────────────────────────────────────────────────────────

def net_pnl(positions: pd.DataFrame, returns: pd.DataFrame) -> pd.Series:
    """Gross P&L minus one-way (spread + slippage) on each unit of turnover."""
    gross = (positions * returns).sum(axis=1)
    cost  = compute_turnover(positions) * TOTAL_ONEWAY_BPS / 10_000
    return gross - cost


def jensen_alpha(strategy_daily: pd.Series, bench_daily: pd.Series) -> tuple[float, float]:
    """Jensen's alpha (annualised) and beta via OLS regression."""
    idx = strategy_daily.index.intersection(bench_daily.index)
    if len(idx) < 30:
        return np.nan, np.nan
    s = strategy_daily.loc[idx].values
    b = bench_daily.loc[idx].values
    slope, intercept, *_ = linregress(b, s)
    return intercept * 252, slope   # (ann_alpha, beta)


def metrics(
    label: str,
    model: str,
    rule: str,
    positions: pd.DataFrame,
    returns: pd.DataFrame,
    topix_oc: pd.Series,
    ew_oc: pd.Series,
) -> dict:
    idx     = positions.index
    ret_oos = returns.loc[idx]
    gross   = (positions * ret_oos).sum(axis=1)
    pnl     = net_pnl(positions, ret_oos)
    turn    = compute_turnover(positions).mean()
    a_top, beta_top = jensen_alpha(pnl, topix_oc.loc[idx])
    a_ew,  beta_ew  = jensen_alpha(pnl, ew_oc.loc[idx])

    return {
        "label":           label,
        "model":           model,
        "rule":            rule,
        "ann_return":      annualized_return(pnl),
        "net_sharpe":      sharpe_ratio(pnl),
        "gross_sharpe":    sharpe_ratio(gross),
        "max_dd":          max_drawdown(pnl),
        "hit_%":           hit_rate(pnl) * 100,
        "daily_turnover":  turn,
        "ann_cost_%":      turn * TOTAL_ONEWAY_BPS / 10_000 * 252 * 100,
        "alpha_vs_topix":  a_top,
        "beta_vs_topix":   beta_top,
        "alpha_vs_ew":     a_ew,
        "beta_vs_ew":      beta_ew,
    }


# ──────────────────────────────────────────────────────────────────────────────
# 0. Data
# ──────────────────────────────────────────────────────────────────────────────
sep("0. DATA")

jp_raw = pd.read_parquet(CACHE_DIR / f"jp_{START[:4]}_{END[:4]}.parquet")
us_raw = pd.read_parquet(CACHE_DIR / f"us_{START[:4]}_{END[:4]}.parquet")

# TOPIX ETF (1306.T) — download separately
topix_cache = CACHE_DIR / "topix_2019_2023.parquet"
if topix_cache.exists():
    topix_raw = pd.read_parquet(topix_cache)
else:
    print("Downloading 1306.T (TOPIX ETF) …")
    topix_raw = yf.download(
        "1306.T", start=START, end=END,
        auto_adjust=True, group_by="column", progress=False, threads=False,
    )
    topix_raw.to_parquet(topix_cache)

# TOPIX open-to-close return
if isinstance(topix_raw.columns, pd.MultiIndex):
    t_close = topix_raw["Close"]["1306.T"]
    t_open  = topix_raw["Open"]["1306.T"]
else:
    t_close = topix_raw["Close"]
    t_open  = topix_raw["Open"]
topix_oc = np.log(t_close / t_open).rename("TOPIX_OC")

# Feature pipeline
us_ret     = compute_close_returns(us_raw)
jp_oc_full = compute_open_to_close_returns(jp_raw)
X_raw, y   = align_signal_and_target(us_ret, jp_oc_full)
features   = build_feature_matrix(X_raw, lags=[1, 2], rolling_windows=[5], normalize=True)
common     = features.dropna().index.intersection(y.index)
X, y       = features.loc[common], y.loc[common]

# Equal-weight sector ETF benchmark (OC return, same universe as y)
ew_oc = y.mean(axis=1).rename("EW_sectors_OC")

print(f"X={X.shape}  y={y.shape}  OOS from ~{X.index[MIN_TRAIN]:%Y-%m-%d}")
print(f"TOPIX OC range: {topix_oc.index[0].date()} – {topix_oc.index[-1].date()}")


# ──────────────────────────────────────────────────────────────────────────────
# 1. Benchmarks
# ──────────────────────────────────────────────────────────────────────────────
sep("1. BENCHMARKS")

cfg0 = BacktestConfig(top_k=3, transaction_cost_bps=99,
                      min_train_periods=MIN_TRAIN, retrain_every=RETRAIN)
# Use a dummy model to get OOS date range
_, _, _preds0 = walk_forward_backtest(X, y, config=cfg0, model_factory=LinearRegression)
oos_idx = _preds0.index

# TOPIX buy-and-hold: hold 1 unit every OOS day
topix_daily = topix_oc.loc[oos_idx].fillna(0)
ew_daily    = ew_oc.loc[oos_idx].fillna(0)

for bname, bpnl in [("TOPIX (1306.T) OC", topix_daily), ("EW sector ETF OC", ew_daily)]:
    print(f"\n  {bname}")
    print(f"    ann_return  : {annualized_return(bpnl):+.4f}")
    print(f"    Sharpe      : {sharpe_ratio(bpnl):+.4f}")
    print(f"    max_DD      : {max_drawdown(bpnl):+.4f}")
    print(f"    hit_%       : {hit_rate(bpnl):.2%}")


# ──────────────────────────────────────────────────────────────────────────────
# 2. Walk-forward predictions (once per model)
# ──────────────────────────────────────────────────────────────────────────────
sep("2. WALK-FORWARD PREDICTIONS")

MODEL_SPECS = {
    "OLS":        LinearRegression,
    "Ridge":      lambda: Ridge(alpha=1.0),
    "ElasticNet": lambda: ElasticNet(alpha=0.001, l1_ratio=0.5, max_iter=5000),
}

model_preds: dict[str, pd.DataFrame] = {}
for mname, factory in MODEL_SPECS.items():
    _, _, preds = walk_forward_backtest(X, y, config=cfg0, model_factory=factory)
    model_preds[mname] = preds
    print(f"  {mname} done  ({len(preds)} OOS days)")


# ──────────────────────────────────────────────────────────────────────────────
# 3. Comparison matrix
# ──────────────────────────────────────────────────────────────────────────────
sep("3. BUILDING COMPARISON MATRIX")

rows: list[dict] = []


def add_row(label, model, rule, pos):
    rows.append(metrics(label, model, rule, pos, y, topix_oc, ew_oc))


# ── A: k sweep, ElasticNet, hold_5d ──────────────────────────────────────────
sep("  A: k = 1–5  (ElasticNet, hold_5d, conservative cost)")

preds_EN = model_preds["ElasticNet"]
for k in [1, 2, 3, 4, 5]:
    pos = hold_days_positions(preds_EN, top_k=k, hold_days=5)
    pos = apply_direction_filter(pos, "long_only")
    label = f"EN|hold5|long_only|k={k}"
    add_row(label, "ElasticNet", f"hold5_k{k}", pos)
    print(f"  k={k} done")

# ── B: buffer zone, ElasticNet ────────────────────────────────────────────────
sep("  B: buffer zone  (ElasticNet, long_only)")

buf_configs = [
    ("buf_entry2_hold5",  dict(entry_k=2, buffer_k=5)),
    ("buf_entry3_hold7",  dict(entry_k=3, buffer_k=7)),
    ("buf_entry2_hold5+hold5d", None),   # buffer(2,5) + periodic 5-day hold
]

for bname, bkwargs in buf_configs:
    if bkwargs is not None:
        pos = buffer_zone_positions(preds_EN, **bkwargs)
    else:
        # buffer(2,5) then snapshot every 5 days
        buf_raw = buffer_zone_positions(preds_EN, entry_k=2, buffer_k=5)
        pos = buf_raw.copy()
        last = pd.Series(0.0, index=buf_raw.columns)
        for i in range(len(buf_raw)):
            if i % 5 == 0:
                last = buf_raw.iloc[i].copy()
            pos.iloc[i] = last
    pos = apply_direction_filter(pos, "long_only")
    add_row(f"EN|{bname}|long_only", "ElasticNet", bname, pos)
    print(f"  {bname} done")

# ── C: model × best rules ─────────────────────────────────────────────────────
sep("  C: model comparison  (long_only, best rules)")

best_rules = [
    ("hold5_k3",          lambda p: apply_direction_filter(hold_days_positions(p, 3, 5), "long_only")),
    ("hold5_k2",          lambda p: apply_direction_filter(hold_days_positions(p, 2, 5), "long_only")),
    ("buf_entry2_hold5",  lambda p: apply_direction_filter(buffer_zone_positions(p, entry_k=2, buffer_k=5), "long_only")),
]
for mname, factory in MODEL_SPECS.items():
    preds = model_preds[mname]
    for rname, rule_fn in best_rules:
        pos = rule_fn(preds)
        add_row(f"{mname}|{rname}", mname, rname, pos)
    print(f"  {mname} done")

# ── D: ElasticNet, hold_5d, k=3, cost sensitivity ─────────────────────────────
# (keep default conservative cost; store extra scenarios separately)

# ── E: Benchmark rows (for table comparison) ──────────────────────────────────
# Add TOPIX and EW as pseudo-rows with no trading cost

for bname, bpnl in [("TOPIX_buy_hold", topix_daily), ("EW_sector_hold", ew_daily)]:
    a_top, beta_top = jensen_alpha(bpnl, topix_oc.loc[bpnl.index])
    a_ew,  beta_ew  = jensen_alpha(bpnl, ew_oc.loc[bpnl.index])
    rows.append({
        "label": bname, "model": "—", "rule": "—",
        "ann_return": annualized_return(bpnl),
        "net_sharpe": sharpe_ratio(bpnl),
        "gross_sharpe": sharpe_ratio(bpnl),
        "max_dd": max_drawdown(bpnl),
        "hit_%": hit_rate(bpnl) * 100,
        "daily_turnover": 0.0,
        "ann_cost_%": 0.0,
        "alpha_vs_topix": a_top,
        "beta_vs_topix":  beta_top,
        "alpha_vs_ew":    a_ew,
        "beta_vs_ew":     beta_ew,
    })


# ──────────────────────────────────────────────────────────────────────────────
# 4. Results
# ──────────────────────────────────────────────────────────────────────────────
sep("4. RESULTS")

df = pd.DataFrame(rows)
df.to_csv(RESULTS_DIR / "longonly_summary.csv", index=False, float_format="%.4f")
print(f"Saved {len(df)} configurations → results/longonly_summary.csv\n")

KEY_COLS = ["label", "ann_return", "net_sharpe", "max_dd",
            "daily_turnover", "ann_cost_%", "alpha_vs_topix", "beta_vs_topix"]

FMT = {
    "ann_return":      "{:+.4f}".format,
    "net_sharpe":      "{:+.4f}".format,
    "max_dd":          "{:+.4f}".format,
    "daily_turnover":  "{:.4f}".format,
    "ann_cost_%":      "{:.2f}".format,
    "alpha_vs_topix":  "{:+.4f}".format,
    "beta_vs_topix":   "{:.3f}".format,
}

def print_table(subset: pd.DataFrame, title: str) -> None:
    print(f"\n  ── {title} ──")
    print(subset[KEY_COLS].reset_index(drop=True).to_string(formatters=FMT, index=True))


# k comparison (ElasticNet, hold_5d)
k_rows = df[df["rule"].str.startswith("hold5_k")].sort_values("rule")
print_table(k_rows, "k=1–5 (ElasticNet, hold_5d, long_only)")

# buffer comparison
buf_rows = df[df["model"] == "ElasticNet"][df[df["model"] == "ElasticNet"]["rule"].str.startswith("buf")]
print_table(buf_rows, "buffer zone (ElasticNet, long_only)")

# model comparison
model_rows = df[df["rule"].isin(["hold5_k3", "hold5_k2", "buf_entry2_hold5"])].sort_values(["rule", "model"])
print_table(model_rows, "model × rule (long_only)")

# Full table sorted by net_sharpe (exclude benchmarks for ranking)
strategy_df = df[~df["label"].str.startswith(("TOPIX", "EW_sector"))].copy()
bench_df    = df[df["label"].str.startswith(("TOPIX", "EW_sector"))].copy()

sep("5. FULL STRATEGY RANKING vs BENCHMARKS")
all_display = pd.concat([
    strategy_df.nlargest(10, "net_sharpe"),
    bench_df,
], ignore_index=True)
print(all_display[KEY_COLS].to_string(formatters=FMT, index=False))


# ──────────────────────────────────────────────────────────────────────────────
# 5. Sector selection frequency for top strategies
# ──────────────────────────────────────────────────────────────────────────────
sep("6. SECTOR SELECTION FREQUENCY  (best strategy: EN|hold5|long_only|k=3)")

from us_sector_strategy.data.fetcher import JP_SECTOR_ETFS

best_pos_k3 = hold_days_positions(preds_EN, top_k=3, hold_days=5)
best_pos_k3 = apply_direction_filter(best_pos_k3, "long_only")
held_pct = (best_pos_k3 > 0).mean() * 100
held_pct = held_pct.rename(index=JP_SECTOR_ETFS).sort_values(ascending=False)
print("\n  % of OOS days each sector is held (top → bottom):")
for sec, pct in held_pct.items():
    bar = "█" * int(pct / 2)
    print(f"  {sec[:40]:<42}  {pct:5.1f}%  {bar}")


# ──────────────────────────────────────────────────────────────────────────────
# 6. Year-by-year breakdown for best 3 strategies
# ──────────────────────────────────────────────────────────────────────────────
sep("7. YEAR-BY-YEAR NET RETURN")

top3_labels = strategy_df.nlargest(3, "net_sharpe")["label"].tolist()
# also include benchmarks
yby_data: dict[str, pd.Series] = {}

for label in top3_labels:
    row = df[df["label"] == label].iloc[0]
    preds = model_preds[row["model"]] if row["model"] in model_preds else None
    if preds is None:
        continue
    if "hold5_k2" in label:
        pos = apply_direction_filter(hold_days_positions(preds, 2, 5), "long_only")
    elif "hold5_k3" in label:
        pos = apply_direction_filter(hold_days_positions(preds, 3, 5), "long_only")
    elif "buf_entry2_hold5" in label:
        pos = apply_direction_filter(buffer_zone_positions(preds, entry_k=2, buffer_k=5), "long_only")
    else:
        continue
    pnl = net_pnl(pos, y.loc[pos.index])
    yby_data[label[:35]] = pnl.resample("Y").sum()

yby_data["TOPIX"] = topix_daily.resample("Y").sum()
yby_data["EW_sectors"] = ew_daily.resample("Y").sum()

yby_df = pd.DataFrame(yby_data)
yby_df.index = yby_df.index.year
print(yby_df.to_string(float_format="{:+.4f}".format))


# ──────────────────────────────────────────────────────────────────────────────
# 7. Top-3 recommendations
# ──────────────────────────────────────────────────────────────────────────────
sep("8. TOP-3 IMPLEMENTATION CANDIDATES")

top3 = strategy_df.nlargest(3, "net_sharpe")

model_notes = {
    "OLS":        "Simple OLS; interpretable coefficients; fast.",
    "Ridge":      "L2 regularisation; stable in short OOS periods.",
    "ElasticNet": "Sparse + L2; selects fewer active US features.",
}

for rank, (_, row) in enumerate(top3.iterrows(), 1):
    print(f"""
  ┌─── #{rank}  {row['label']}
  │  Model      : {row['model']}  ({model_notes.get(row['model'], '')})
  │  Rule       : {row['rule']}
  │  ann return : {row['ann_return']:+.2%}   net Sharpe: {row['net_sharpe']:+.3f}
  │  max DD     : {row['max_dd']:+.3f}          hit rate:  {row['hit_%']:.1f}%
  │  turnover   : {row['daily_turnover']:.3f}/day     ann cost:  {row['ann_cost_%']:.2f}%/yr
  │  α vs TOPIX : {row['alpha_vs_topix']:+.4f}/yr    β vs TOPIX: {row['beta_vs_topix']:.3f}
  │  α vs EW    : {row['alpha_vs_ew']:+.4f}/yr    β vs EW:    {row['beta_vs_ew']:.3f}
  └─────────────────────────────────────────────────────────────""")

print(f"""
Cost assumption used throughout
────────────────────────────────
  One-way spread:    {SPREAD_1WAY_BPS} bps
  One-way slippage:  {SLIPPAGE_1WAY_BPS} bps
  Total one-way:     {TOTAL_ONEWAY_BPS} bps  (no borrow cost for long-only)

  Note: actual spread for 1615.T (¥143, tick=¥1) ≥ 70 bps one-way.
  For positions dominated by such ETFs the {TOTAL_ONEWAY_BPS}-bps assumption
  is OPTIMISTIC. Prefer higher-priced / higher-AUM ETFs in practice.
""")

print("Done.")
