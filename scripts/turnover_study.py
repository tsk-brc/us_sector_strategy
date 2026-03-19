"""Turnover reduction study.

For each combination of (model, position rule, direction):
  - generate walk-forward predictions
  - apply position rule
  - compute gross / net Sharpe, turnover, cost, IC

Results → results/summary.csv
Top-3 recommendations printed at end.

Usage
-----
    python scripts/turnover_study.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet, LinearRegression, Ridge

from us_sector_strategy.backtest.engine import (
    BacktestConfig,
    compute_pnl,
    compute_turnover,
    walk_forward_backtest,
)
from us_sector_strategy.backtest.position_rules import (
    apply_direction_filter,
    buffer_zone_positions,
    hold_days_positions,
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

START, END = "2019-01-01", "2023-12-31"
COST_BPS   = 5.0
MIN_TRAIN  = 252
RETRAIN    = 63


def sep(title: str, w: int = 72) -> None:
    print(f"\n{'=' * w}\n{title}\n{'=' * w}")


def fmt(v: float, pct: bool = False) -> str:
    if np.isnan(v):
        return "  nan "
    return f"{v * 100:+6.1f}%" if pct else f"{v:+7.4f}"


# ──────────────────────────────────────────────────────────────────────────────
# 0. Data
# ──────────────────────────────────────────────────────────────────────────────
sep("0. DATA")

us_cache = CACHE_DIR / f"us_{START[:4]}_{END[:4]}.parquet"
jp_cache = CACHE_DIR / f"jp_{START[:4]}_{END[:4]}.parquet"

us_raw = pd.read_parquet(us_cache) if us_cache.exists() else fetch_us_sectors(START, END)
jp_raw = pd.read_parquet(jp_cache) if jp_cache.exists() else fetch_jp_sectors(START, END)

if not us_cache.exists(): us_raw.to_parquet(us_cache)
if not jp_cache.exists(): jp_raw.to_parquet(jp_cache)

us_ret = compute_close_returns(us_raw)
jp_oc  = compute_open_to_close_returns(jp_raw)
X_raw, y = align_signal_and_target(us_ret, jp_oc)
features  = build_feature_matrix(X_raw, lags=[1, 2], rolling_windows=[5], normalize=True)
common    = features.dropna().index.intersection(y.index)
X, y      = features.loc[common], y.loc[common]
print(f"X={X.shape}, y={y.shape}  OOS from ~{X.index[MIN_TRAIN]:%Y-%m-%d}")


# ──────────────────────────────────────────────────────────────────────────────
# 1. Walk-forward predictions (once per model)
# ──────────────────────────────────────────────────────────────────────────────
sep("1. GENERATING PREDICTIONS (3 models)")

MODEL_SPECS: dict = {
    "OLS":        lambda: LinearRegression(),
    "Ridge":      lambda: Ridge(alpha=1.0),
    "ElasticNet": lambda: ElasticNet(alpha=0.001, l1_ratio=0.5, max_iter=5000),
}
cfg = BacktestConfig(
    top_k=3, transaction_cost_bps=COST_BPS,
    min_train_periods=MIN_TRAIN, retrain_every=RETRAIN,
)

model_preds: dict[str, pd.DataFrame] = {}
model_ic:    dict[str, dict]         = {}

for mname, factory in MODEL_SPECS.items():
    _, _, preds = walk_forward_backtest(X, y, config=cfg, model_factory=factory)
    model_preds[mname] = preds
    ret_oos = y.loc[preds.index]
    ic_ser  = information_coefficient(preds, ret_oos)
    model_ic[mname] = ic_summary(ic_ser)
    print(f"  {mname:12}  IC={model_ic[mname]['IC_mean']:+.4f}  ICIR={model_ic[mname]['ICIR']:+.4f}")


# ──────────────────────────────────────────────────────────────────────────────
# Helper: compute one row of metrics
# ──────────────────────────────────────────────────────────────────────────────

def metrics_row(
    label: str,
    model: str,
    rule: str,
    direction: str,
    positions: pd.DataFrame,
    ic_stats: dict,
) -> dict:
    ret_oos   = y.loc[positions.index]
    gross_pnl = (positions * ret_oos).sum(axis=1)
    net_pnl   = compute_pnl(positions, ret_oos, COST_BPS)
    turn      = compute_turnover(positions).mean()

    return {
        "label":         label,
        "model":         model,
        "rule":          rule,
        "direction":     direction,
        "gross_return":  annualized_return(gross_pnl),
        "net_return":    annualized_return(net_pnl),
        "gross_sharpe":  sharpe_ratio(gross_pnl),
        "net_sharpe":    sharpe_ratio(net_pnl),
        "max_drawdown":  max_drawdown(net_pnl),
        "hit_rate":      hit_rate(net_pnl),
        "daily_turnover": turn,
        "ann_cost_pct":  turn * COST_BPS / 10_000 * 252,
        "IC_mean":       ic_stats["IC_mean"],
        "ICIR":          ic_stats["ICIR"],
    }


# ──────────────────────────────────────────────────────────────────────────────
# 2. Build comparison matrix
# ──────────────────────────────────────────────────────────────────────────────
#
# Axes:
#   A) hold_days: 1, 3, 5, 10      (item 1 + item 3 weekly variants)
#   B) buffer zone: no_buf, buf(2,5), buf(3,7)   (item 2)
#   C) direction: long_short, long_only, short_only, market_neutral  (item 5)
#   D) model: OLS, Ridge, ElasticNet   (item 4)
#
# To keep the matrix manageable we run:
#   hold_days × direction for ElasticNet (items 1, 3, 5)
#   buffer × direction for ElasticNet   (item 2, 5)
#   model × best_rule × long_short      (item 4)

rows: list[dict] = []

DIRECTIONS = ["long_short", "long_only", "short_only", "market_neutral"]
HOLD_DAYS  = [1, 3, 5, 10]   # 1≡daily, 3≡~2x/wk, 5≡weekly, 10≡biweekly

sep("2. SECTION A — hold_days × direction  (ElasticNet, k=3)")

for hd in HOLD_DAYS:
    hd_label = {1: "daily", 3: "2x/wk", 5: "weekly", 10: "2-weekly"}[hd]
    preds = model_preds["ElasticNet"]
    for dirn in DIRECTIONS:
        pos = hold_days_positions(preds, top_k=3, hold_days=hd)
        pos = apply_direction_filter(pos, dirn)
        label = f"hold{hd}_{hd_label}|{dirn}"
        rows.append(metrics_row(label, "ElasticNet", f"hold_{hd}d", dirn, pos, model_ic["ElasticNet"]))
    print(f"  hold_days={hd} ({hd_label}) done")

sep("3. SECTION B — buffer_zone × direction  (ElasticNet, k=3)")

BUFFER_CONFIGS = [
    ("buf_2_5",  dict(entry_k=2, buffer_k=5)),
    ("buf_3_7",  dict(entry_k=3, buffer_k=7)),
    ("buf_2_5_hold3", None),   # buffer(2,5) + hold 3 days
]

for buf_name, buf_kwargs in BUFFER_CONFIGS:
    preds = model_preds["ElasticNet"]
    for dirn in DIRECTIONS:
        if buf_kwargs is not None:
            pos = buffer_zone_positions(preds, **buf_kwargs)
        else:
            # buffer(2,5) then apply 3-day hold
            pos = buffer_zone_positions(preds, entry_k=2, buffer_k=5)
            # use the hold_existing helper: only adopt new pos every 3 days
            result = pd.DataFrame(0.0, index=pos.index, columns=pos.columns)
            last = pd.Series(0.0, index=pos.columns)
            for i in range(len(pos)):
                if i % 3 == 0:
                    last = pos.iloc[i].copy()
                result.iloc[i] = last
            pos = result
        pos = apply_direction_filter(pos, dirn)
        rows.append(metrics_row(buf_name + "|" + dirn, "ElasticNet", buf_name, dirn, pos, model_ic["ElasticNet"]))
    print(f"  {buf_name} done")

sep("4. SECTION C — model comparison  (best rule per earlier analysis)")

# Best rule candidates: hold_3, hold_5, buf_2_5 — compare across models & directions
BEST_RULES = [
    ("hold_3d",  lambda p: hold_days_positions(p, 3, 3)),
    ("hold_5d",  lambda p: hold_days_positions(p, 3, 5)),
    ("buf_2_5",  lambda p: buffer_zone_positions(p, entry_k=2, buffer_k=5)),
]

for mname, factory in MODEL_SPECS.items():
    preds = model_preds[mname]
    for rule_name, rule_fn in BEST_RULES:
        for dirn in DIRECTIONS:
            pos = rule_fn(preds)
            pos = apply_direction_filter(pos, dirn)
            rows.append(metrics_row(
                f"{mname}|{rule_name}|{dirn}", mname, rule_name, dirn, pos, model_ic[mname]
            ))
    print(f"  {mname} done")


# ──────────────────────────────────────────────────────────────────────────────
# 5. Assemble summary
# ──────────────────────────────────────────────────────────────────────────────
sep("5. RESULTS")

df = pd.DataFrame(rows)

# Save full table
df.to_csv(RESULTS_DIR / "summary.csv", index=False, float_format="%.4f")
print(f"Saved {len(df)} configurations → results/summary.csv")


def print_section(title: str, subset: pd.DataFrame, n: int = 10) -> None:
    print(f"\n  ── {title} ──")
    cols = ["label", "gross_sharpe", "net_sharpe", "daily_turnover",
            "ann_cost_pct", "max_drawdown", "IC_mean"]
    top = subset.nlargest(n, "net_sharpe")[cols].reset_index(drop=True)
    top.index += 1
    fmts = {
        "gross_sharpe":   "{:+.3f}".format,
        "net_sharpe":     "{:+.3f}".format,
        "daily_turnover": "{:.3f}".format,
        "ann_cost_pct":   "{:.3f}".format,
        "max_drawdown":   "{:+.3f}".format,
        "IC_mean":        "{:+.4f}".format,
    }
    print(top.to_string(formatters=fmts))


# A: hold_days (ElasticNet, long_short only)
hold_ls = df[(df["model"] == "ElasticNet") &
             (df["rule"].str.startswith("hold_")) &
             (df["direction"] == "long_short")]
print_section("hold_days × long_short (ElasticNet)", hold_ls, n=4)

# B: hold_days × direction
hold_all = df[(df["model"] == "ElasticNet") & (df["rule"].str.startswith("hold_"))]
print_section("hold_days × direction — top 10 (ElasticNet)", hold_all, n=10)

# C: buffer zone
buf_all = df[(df["model"] == "ElasticNet") & (df["rule"].str.startswith("buf_"))]
print_section("buffer_zone × direction — top 10 (ElasticNet)", buf_all, n=10)

# D: model comparison (hold_3d or hold_5d, long_short)
mc = df[df["rule"].isin(["hold_3d", "hold_5d", "buf_2_5"]) & (df["direction"] == "long_short")]
print_section("model × rule  (long_short only) — top 10", mc, n=10)

# E: weekly rebalancing highlight
print("\n  ── Weekly rebalancing comparison (ElasticNet, long_short) ──")
weekly = df[
    (df["model"] == "ElasticNet") &
    (df["rule"].isin(["hold_1d", "hold_3d", "hold_5d", "hold_10d"])) &
    (df["direction"] == "long_short")
][["rule", "gross_sharpe", "net_sharpe", "daily_turnover", "ann_cost_pct", "max_drawdown"]]
print(weekly.sort_values("rule").to_string(
    index=False,
    formatters={c: "{:+.4f}".format for c in weekly.select_dtypes("float").columns}
))


# ──────────────────────────────────────────────────────────────────────────────
# 6. Top 3 recommendations
# ──────────────────────────────────────────────────────────────────────────────
sep("6. TOP-3 RECOMMENDATIONS")

top3 = df.nlargest(3, "net_sharpe")

for rank, (_, row) in enumerate(top3.iterrows(), 1):
    print(f"""
  #{rank}  {row['label']}
       model={row['model']}  rule={row['rule']}  direction={row['direction']}
       net Sharpe : {row['net_sharpe']:+.4f}   gross Sharpe: {row['gross_sharpe']:+.4f}
       net return : {row['net_return']:+.4f}   max DD:       {row['max_drawdown']:+.4f}
       turnover   : {row['daily_turnover']:.4f}/day   ann cost: {row['ann_cost_pct']:.4f} ({row['ann_cost_pct']*100:.2f}%/yr)
       IC mean    : {row['IC_mean']:+.4f}   ICIR: {row['ICIR']:+.4f}""")


# ──────────────────────────────────────────────────────────────────────────────
# 7. Bottleneck evolution
# ──────────────────────────────────────────────────────────────────────────────
sep("7. TURNOVER vs NET SHARPE TRADE-OFF  (ElasticNet, long_short)")

ls_enet = df[
    (df["model"] == "ElasticNet") &
    (df["direction"] == "long_short")
][["rule", "net_sharpe", "gross_sharpe", "daily_turnover", "ann_cost_pct"]].sort_values("daily_turnover")

print(ls_enet.to_string(
    index=False,
    formatters={c: "{:+.4f}".format for c in ls_enet.select_dtypes("float").columns}
))

print("\nDone.")
