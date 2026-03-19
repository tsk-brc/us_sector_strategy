"""Two-stage execution realism analysis for the CC strategy.

The CC backtest in cc_strategy.py treats JP close-to-close return as a
single investable quantity. In practice, CC = overnight + OC, and the two
legs must be captured separately because the US signal is NOT known at
JP close time:

Timeline (JST):
  15:30 JP close (day d)   ← US signal UNKNOWN (NYSE hasn't opened yet)
  00:00–05:30 US session
  06:00 US close           ← US signal KNOWN
  09:00 JP open (day d+1)  ← enter sector ETFs based on yesterday's US signal

Two-stage implementation:
  Stage 1 (overnight):  at JP close day d, buy TOPIX mini futures
                        → captures overnight gap *without sector selection*
                        → cost: futures round-trip ~1 bps
  Stage 2 (intraday):   at JP open day d+1, exit futures + enter sector ETFs
                        → captures OC intraday *with sector selection alpha*
                        → cost: ETF round-trip ~30-60 bps per unit turnover

Key question: Does the sector selection alpha in the OC leg compensate
for the extra ETF cost vs just holding TOPIX passively?

Sections
--------
0. Return decomposition sanity check
1. Pure CC upper bound (no implementation friction)
2. Realistic 2-stage execution
   a. Stage-1 only (TOPIX overnight, no sector selection)
   b. Stage-2 only (OC with sector selection, same as old strategy)
   c. Full 2-stage combined
3. Cost sensitivity: TOPIX futures + ETF round-trip grid
4. Conclusion table

Usage
-----
    python scripts/execution_realism.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

import numpy as np
import pandas as pd
from scipy.stats import linregress
from sklearn.linear_model import ElasticNet, Ridge

from us_sector_strategy.backtest.engine import (
    BacktestConfig,
    compute_turnover,
    walk_forward_backtest,
)
from us_sector_strategy.backtest.position_rules import (
    apply_direction_filter,
    hold_days_positions,
)
from us_sector_strategy.evaluation.metrics import (
    annualized_return,
    hit_rate,
    information_coefficient,
    ic_summary,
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
MIN_TRAIN  = 252
RETRAIN    = 63
TOP_K      = 3
HOLD_DAYS  = 5   # weekly rebalancing — best from turnover_study

# Cost assumptions
ETF_SPREAD_BPS  = 20   # one-way spread
ETF_SLIP_BPS    = 10   # one-way slippage
ETF_RT_BPS      = ETF_SPREAD_BPS + ETF_SLIP_BPS   # 30 bps round-trip per unit
FUT_RT_BPS      = 1    # TOPIX mini futures round-trip (very liquid)


def sep(t: str, w: int = 72) -> None:
    print(f"\n{'=' * w}\n{t}\n{'=' * w}")


def alpha_beta(strat: pd.Series, bench: pd.Series) -> tuple[float, float]:
    idx = strat.index.intersection(bench.index)
    if len(idx) < 30:
        return np.nan, np.nan
    slope, intercept, *_ = linregress(bench.loc[idx].values, strat.loc[idx].values)
    return intercept * 252, slope


def metrics(label: str, pnl: pd.Series, bench: pd.Series) -> dict:
    a, b = alpha_beta(pnl, bench.loc[pnl.index])
    return {
        "label":        label,
        "ann_return":   annualized_return(pnl),
        "net_sharpe":   sharpe_ratio(pnl),
        "max_dd":       max_drawdown(pnl),
        "hit_%":        hit_rate(pnl) * 100,
        "alpha_topix":  a,
        "beta_topix":   b,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 0. Load & decompose
# ─────────────────────────────────────────────────────────────────────────────
sep("0. DATA & RETURN DECOMPOSITION")

jp_raw = pd.read_parquet(CACHE_DIR / f"jp_{START[:4]}_{END[:4]}.parquet")
us_raw = pd.read_parquet(CACHE_DIR / f"us_{START[:4]}_{END[:4]}.parquet")

jp_close = jp_raw["Close"]
jp_open  = jp_raw["Open"]

jp_on_df = np.log(jp_open  / jp_close.shift(1))   # overnight
jp_oc_df = np.log(jp_close / jp_open)             # OC intraday
jp_cc_df = np.log(jp_close / jp_close.shift(1))   # CC = on + oc

# TOPIX
topix_raw = pd.read_parquet(CACHE_DIR / "topix_2019_2023.parquet")
if isinstance(topix_raw.columns, pd.MultiIndex):
    tc, to = topix_raw["Close"]["1306.T"], topix_raw["Open"]["1306.T"]
else:
    tc, to = topix_raw["Close"], topix_raw["Open"]
topix_cc  = np.log(tc / tc.shift(1)).rename("TOPIX_CC")
topix_on  = np.log(to / tc.shift(1)).rename("TOPIX_ON")
topix_oc  = np.log(tc / to).rename("TOPIX_OC")

us_ret = compute_close_returns(us_raw)

# Feature pipeline (CC target for walk-forward)
X_raw, y_cc = align_signal_and_target(us_ret, jp_cc_df)
features = build_feature_matrix(X_raw, lags=[1, 2], rolling_windows=[5], normalize=True)
common = features.dropna().index.intersection(y_cc.index)
X_cc, y_cc = features.loc[common], y_cc.loc[common]

# Feature pipeline (OC target for OC model)
X_raw_oc, y_oc = align_signal_and_target(us_ret, jp_oc_df)
feat_oc = build_feature_matrix(X_raw_oc, lags=[1, 2], rolling_windows=[5], normalize=True)
c2 = feat_oc.dropna().index.intersection(y_oc.index)
X_oc, y_oc = feat_oc.loc[c2], y_oc.loc[c2]

# Overnight per-sector aligned to same index as OC
X_raw_on, y_on = align_signal_and_target(us_ret, jp_on_df)

print(f"CC dataset : X={X_cc.shape}  y={y_cc.shape}")
print(f"OC dataset : X={X_oc.shape}  y={y_oc.shape}")

ann_on = y_on.mean(axis=1).mean() * 252
ann_oc = y_oc.mean(axis=1).mean() * 252
ann_cc = y_cc.mean(axis=1).mean() * 252
print(f"\nCross-sector mean annualised returns (full sample):")
print(f"  overnight : {ann_on:+.4f}")
print(f"  OC        : {ann_oc:+.4f}")
print(f"  CC        : {ann_cc:+.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# 1. Walk-forward predictions (ElasticNet — best from cc_strategy)
# ─────────────────────────────────────────────────────────────────────────────
sep("1. WALK-FORWARD PREDICTIONS")

cfg = BacktestConfig(top_k=TOP_K, transaction_cost_bps=99,
                     min_train_periods=MIN_TRAIN, retrain_every=RETRAIN)

_, _, preds_cc = walk_forward_backtest(
    X_cc, y_cc, config=cfg,
    model_factory=lambda: ElasticNet(alpha=0.001, l1_ratio=0.5, max_iter=5000),
)
_, _, preds_oc = walk_forward_backtest(
    X_oc, y_oc, config=cfg,
    model_factory=lambda: ElasticNet(alpha=0.001, l1_ratio=0.5, max_iter=5000),
)

# Common OOS index
oos_idx = preds_cc.index.intersection(preds_oc.index)
preds_cc = preds_cc.loc[oos_idx]
preds_oc = preds_oc.loc[oos_idx]
y_cc_oos = y_cc.loc[oos_idx]
y_oc_oos = y_oc.loc[oos_idx]

# Align overnight returns to OOS dates
y_on_oos = jp_on_df.loc[oos_idx].reindex(columns=y_oc_oos.columns)

ic_cc = information_coefficient(preds_cc, y_cc_oos)
ic_oc = information_coefficient(preds_oc, y_oc_oos)
print(f"  CC model IC: mean={ic_cc.mean():+.5f}  ICIR={ic_cc.mean()/ic_cc.std():+.5f}")
print(f"  OC model IC: mean={ic_oc.mean():+.5f}  ICIR={ic_oc.mean()/ic_oc.std():+.5f}")
print(f"  OOS period: {oos_idx[0]:%Y-%m-%d} → {oos_idx[-1]:%Y-%m-%d}  ({len(oos_idx)} days)")


# ─────────────────────────────────────────────────────────────────────────────
# 2. Build positions (hold_5d, long_only — best from cc_strategy)
# ─────────────────────────────────────────────────────────────────────────────
sep("2. POSITION CONSTRUCTION  (ElasticNet, hold_5d, long_only)")

pos_cc = hold_days_positions(preds_cc, top_k=TOP_K, hold_days=HOLD_DAYS)
pos_cc = apply_direction_filter(pos_cc, "long_only")

pos_oc = hold_days_positions(preds_oc, top_k=TOP_K, hold_days=HOLD_DAYS)
pos_oc = apply_direction_filter(pos_oc, "long_only")

turn_cc = compute_turnover(pos_cc).mean()
turn_oc = compute_turnover(pos_oc).mean()
print(f"  CC positions daily turnover: {turn_cc:.4f}")
print(f"  OC positions daily turnover: {turn_oc:.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# 3. Strategy P&L under each execution scenario
# ─────────────────────────────────────────────────────────────────────────────
sep("3. EXECUTION SCENARIOS")

print("""
Scenario A — CC upper bound (used in cc_strategy.py)
  Assumption: can enter at JP close d and exit at JP close d+1
  Reality:    US signal not available at JP close; NOT directly implementable
  Cost:       ETF round-trip on turnover

Scenario B — Stage 1 only: TOPIX overnight beta
  Action:     Buy TOPIX mini futures at JP close; exit at JP open next day
  Signal:     None (equal-weight, no sector selection)
  Cost:       futures round-trip on full position = FUT_RT_BPS each rebalance

Scenario C — Stage 2 only: OC sector selection (old strategy)
  Action:     Enter sector ETFs at JP open; exit at JP close
  Signal:     OC model predictions (US signal known at open)
  Cost:       ETF round-trip on sector ETF turnover

Scenario D — Full 2-stage: overnight beta + OC sector selection
  Action:     Stage 1 + Stage 2
  Cost:       Futures RT (stage 1 turn) + ETF RT (stage 2 turn)
  Note:       Stage 1 position = EW long_only (no sector signal)
              Stage 2 position = OC model signal
""")

topix_bench = topix_cc.loc[oos_idx].fillna(0)


# ── Scenario A: CC upper bound ───────────────────────────────────────────────
gross_cc = (pos_cc * y_cc_oos).sum(axis=1)
cost_cc  = compute_turnover(pos_cc) * ETF_RT_BPS / 10_000
pnl_A    = gross_cc - cost_cc

# ── Scenario B: TOPIX overnight beta ────────────────────────────────────────
# Equal-weight long position (normalized to full investment)
n_sectors = pos_cc.shape[1]
ew_pos = pd.DataFrame(1.0 / n_sectors, index=oos_idx, columns=pos_cc.columns)

# Stage 1 P&L = EW overnight returns
pnl_on_gross = (ew_pos * y_on_oos).sum(axis=1)
# Futures cost: rebalanced only on hold_days (positions change every HOLD_DAYS)
fut_turn = compute_turnover(pos_cc)   # proxy: futures rebalance tracks ETF rebalance schedule
cost_B = fut_turn * FUT_RT_BPS / 10_000
pnl_B = pnl_on_gross - cost_B

# ── Scenario C: OC sector selection ─────────────────────────────────────────
gross_oc = (pos_oc * y_oc_oos).sum(axis=1)
cost_C   = compute_turnover(pos_oc) * ETF_RT_BPS / 10_000
pnl_C    = gross_oc - cost_C

# ── Scenario D: Full 2-stage (B overnight + C intraday OC) ──────────────────
# Day d total: overnight from EW position + OC from sector selection
pnl_D = pnl_B + pnl_C

# Note: strictly, Stage 2 sector ETF cost should be on the delta between
# the futures EW position and the OC target position. For simplicity we
# use the OC position turnover as the ETF cost (conservative — futures are
# already paid for in Stage 1).


# ─────────────────────────────────────────────────────────────────────────────
# 4. Summary table
# ─────────────────────────────────────────────────────────────────────────────
sep("4. RESULTS SUMMARY")

scenarios = [
    ("A: CC upper bound (cc_strategy.py)",          pnl_A),
    ("B: Stage1 TOPIX overnight only",              pnl_B),
    ("C: Stage2 OC sector selection only",          pnl_C),
    ("D: Full 2-stage (B + C)",                     pnl_D),
    ("Bench: TOPIX buy-hold CC",                    topix_bench),
]

rows = []
for label, pnl in scenarios:
    rows.append(metrics(label, pnl, topix_bench))

result_df = pd.DataFrame(rows)
result_df.to_csv(RESULTS_DIR / "execution_scenarios.csv", index=False, float_format="%.4f")
print(f"Saved → results/execution_scenarios.csv\n")

KEY = ["label", "ann_return", "net_sharpe", "max_dd", "hit_%", "alpha_topix", "beta_topix"]
FMT = {
    "ann_return":   "{:+.4f}".format,
    "net_sharpe":   "{:+.4f}".format,
    "max_dd":       "{:+.4f}".format,
    "hit_%":        "{:.1f}".format,
    "alpha_topix":  "{:+.4f}".format,
    "beta_topix":   "{:.3f}".format,
}
print(result_df[KEY].to_string(index=False, formatters=FMT))


# ─────────────────────────────────────────────────────────────────────────────
# 5. Gross vs net decomposition per scenario
# ─────────────────────────────────────────────────────────────────────────────
sep("5. GROSS VS NET DECOMPOSITION")

print(f"\n  Cost parameters: ETF {ETF_RT_BPS}bps RT, Futures {FUT_RT_BPS}bps RT\n")

# Scenario A
print(f"  [A] CC upper bound")
print(f"      gross Sharpe: {sharpe_ratio(gross_cc):+.3f}   ann cost: {cost_cc.mean()*252*100:+.2f}%/yr")
print(f"      net   Sharpe: {sharpe_ratio(pnl_A):+.3f}   ann return: {annualized_return(pnl_A):+.4f}")

# Scenario B
print(f"\n  [B] Stage1 overnight only")
print(f"      gross Sharpe: {sharpe_ratio(pnl_on_gross):+.3f}   ann overnight: {annualized_return(pnl_on_gross):+.4f}")
print(f"      ann cost:     {cost_B.mean()*252*100:+.2f}%/yr (futures)")
print(f"      net   Sharpe: {sharpe_ratio(pnl_B):+.3f}")

# Scenario C
print(f"\n  [C] Stage2 OC only")
print(f"      gross Sharpe: {sharpe_ratio(gross_oc):+.3f}   ann OC: {annualized_return(gross_oc):+.4f}")
print(f"      ann cost:     {cost_C.mean()*252*100:+.2f}%/yr (ETF)")
print(f"      net   Sharpe: {sharpe_ratio(pnl_C):+.3f}")

# Scenario D
print(f"\n  [D] Full 2-stage (overnight + OC)")
pnl_D_gross = pnl_on_gross + gross_oc
cost_D_total = cost_B + cost_C
print(f"      gross Sharpe: {sharpe_ratio(pnl_D_gross):+.3f}   ann gross: {annualized_return(pnl_D_gross):+.4f}")
print(f"      ann cost:     {cost_D_total.mean()*252*100:+.2f}%/yr (futures + ETF)")
print(f"      net   Sharpe: {sharpe_ratio(pnl_D):+.3f}   ann return: {annualized_return(pnl_D):+.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# 6. Cost sensitivity grid (ETF round-trip × futures round-trip)
# ─────────────────────────────────────────────────────────────────────────────
sep("6. COST SENSITIVITY  (Scenario D — Full 2-stage net Sharpe)")

ETF_SCENARIOS   = [20, 30, 40, 60]   # round-trip bps
FUT_SCENARIOS   = [1, 2, 5]          # round-trip bps

print(f"\n  Net Sharpe (Scenario D) — rows=ETF RT bps, cols=Futures RT bps\n")
header = "ETF_RT \\ FUT_RT |" + "".join(f" {f:6d}bps" for f in FUT_SCENARIOS)
print("  " + header)
print("  " + "-" * len(header))

for etf in ETF_SCENARIOS:
    row_str = f"  {etf:14d}bps |"
    for fut in FUT_SCENARIOS:
        c_B = compute_turnover(pos_cc) * fut / 10_000
        c_C = compute_turnover(pos_oc) * etf / 10_000
        pnl_sens = (pnl_on_gross - c_B) + (gross_oc - c_C)
        row_str += f" {sharpe_ratio(pnl_sens):+7.3f}"
    print(row_str)


# ─────────────────────────────────────────────────────────────────────────────
# 7. Year-by-year for all scenarios
# ─────────────────────────────────────────────────────────────────────────────
sep("7. YEAR-BY-YEAR NET RETURN")

yby = {
    "A_CC_upper":     pnl_A.resample("Y").sum(),
    "B_overnight_EW": pnl_B.resample("Y").sum(),
    "C_OC_sector":    pnl_C.resample("Y").sum(),
    "D_full_2stage":  pnl_D.resample("Y").sum(),
    "TOPIX_CC":       topix_bench.resample("Y").sum(),
}
yby_df = pd.DataFrame(yby)
yby_df.index = yby_df.index.year
print(yby_df.to_string(float_format="{:+.4f}".format))


# ─────────────────────────────────────────────────────────────────────────────
# 8. Key insight
# ─────────────────────────────────────────────────────────────────────────────
sep("8. CONCLUSION")

sharpe_A = sharpe_ratio(pnl_A)
sharpe_B = sharpe_ratio(pnl_B)
sharpe_C = sharpe_ratio(pnl_C)
sharpe_D = sharpe_ratio(pnl_D)
sharpe_T = sharpe_ratio(topix_bench)

alpha_B, _ = alpha_beta(pnl_B, topix_bench)
alpha_C, _ = alpha_beta(pnl_C, topix_bench)
alpha_D, _ = alpha_beta(pnl_D, topix_bench)

print(f"""
  CC upper bound (Scenario A):   Sharpe {sharpe_A:+.3f}   ← NOT implementable directly
  TOPIX overnight EW (B):        Sharpe {sharpe_B:+.3f}   α={alpha_B:+.4f}/yr vs TOPIX
  OC sector selection (C):       Sharpe {sharpe_C:+.3f}   α={alpha_C:+.4f}/yr vs TOPIX
  Full 2-stage B+C (D):          Sharpe {sharpe_D:+.3f}   α={alpha_D:+.4f}/yr vs TOPIX
  TOPIX buy-hold benchmark:      Sharpe {sharpe_T:+.3f}

【Interpretation】
  • The CC strategy's apparent improvement over OC comes almost entirely
    from the overnight component — which can only be captured as undifferentiated
    beta via TOPIX futures (Scenario B), NOT as sector-selection alpha.

  • The sector-selection alpha in the OC leg (Scenario C) is weak or negative
    because the US signal correlates negatively with OC returns on average
    (overnight gap mean-reversion kills OC intraday alpha).

  • Full 2-stage (D) combines overnight beta (B) + OC selection (C). The
    overnight beta contribution dominates; the OC selection adds little
    or even detracts after costs.

  • The only genuine signal-driven alpha in this framework is in overnight
    cross-SECTOR prediction — but with ETF entry at JP open we capture OC,
    not overnight. This is the fundamental tension.

【Implications for next steps】
  1. To extract overnight sector alpha:
     → Need sector-level overnight futures/forwards (not currently available
       for NEXT FUNDS ETFs; Nikkei sector index futures on OSE could work)
  2. To improve OC alpha:
     → Expand features (FX, VIX, UST yields, sector-specific factors)
       since current US-sector-only signal has IC ≈ 0.05 for OC
  3. Practical recommendation:
     → Stage B alone (EW overnight via TOPIX futures) gives pure market beta
       — just hold TOPIX mini futures or a TOPIX ETF (no signal needed)
     → Stage C (OC sector) is the true alpha engine; requires improved IC to
       overcome 30-60bps ETF round-trip costs at weekly rebalancing
""")

print("Done.")
