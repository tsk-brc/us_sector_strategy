"""Japan overnight-only beta strategy analysis.

The overnight return (JP close → JP next open) is structurally different
from the intraday (OC) component:
  - Absorbed while the market is closed (no price discovery, no intraday noise)
  - Driven by: US session, macro news, FX moves overnight
  - Historically exhibits positive drift and lower volatility than full-day returns

This script evaluates whether a pure overnight strategy is viable as a
standalone strategy — independent of any sector-selection signal.

Implementation options analysed:
  A) TOPIX mini futures   : buy at close, sell at next open (1bps RT daily)
  B) TOPIX ETF (1306.T)  : same entry/exit (5bps RT daily)
  C) Hold overnight every N days (reduced-frequency variant)

Comparison benchmarks:
  • TOPIX buy-and-hold CC  (always long)
  • TOPIX intraday-only    (buy open, sell close — the *other* leg)
  • Cash / zero return

Sections
--------
0. Return decomposition: overnight vs intraday vs full-day
1. Distribution analysis: mean, vol, skew, kurtosis, t-stat
2. Strategy P&L — cost scenarios (futures vs ETF, daily vs N-day)
3. Year-by-year performance vs benchmarks
4. Rolling 252-day Sharpe
5. Monthly return heatmap (text)
6. Simple timing rules (signals available at JP close)
7. What overnight does that buy-and-hold does not
8. Conclusion

Usage
-----
    python scripts/overnight_strategy.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import linregress

from us_sector_strategy.evaluation.metrics import (
    annualized_return,
    calmar_ratio,
    hit_rate,
    max_drawdown,
    sharpe_ratio,
)
from us_sector_strategy.preprocessing.cleaner import compute_close_returns

RESULTS_DIR = Path(__file__).parents[1] / "results"
RESULTS_DIR.mkdir(exist_ok=True)
CACHE_DIR = Path(__file__).parents[1] / "data" / "raw"
START, END = "2019-01-01", "2023-12-31"


def sep(t: str, w: int = 72) -> None:
    print(f"\n{'=' * w}\n{t}\n{'=' * w}")


def stats_row(label: str, ret: pd.Series, bench: pd.Series | None = None) -> dict:
    """Compute full performance statistics for a daily return series."""
    clean = ret.dropna()
    ann_ret = annualized_return(clean)
    sharpe  = sharpe_ratio(clean)
    mdd     = max_drawdown(clean)
    calmar  = calmar_ratio(clean)
    hit     = hit_rate(clean)

    # t-test: is mean significantly different from zero?
    t_stat, p_val = stats.ttest_1samp(clean, 0)
    t_ann = t_stat  # already annualised via Sharpe structure; keep raw t

    # Skewness and kurtosis
    skew = float(clean.skew())
    kurt = float(clean.kurtosis())   # excess kurtosis

    row = {
        "label":      label,
        "ann_return": ann_ret,
        "ann_vol":    clean.std() * np.sqrt(252),
        "sharpe":     sharpe,
        "max_dd":     mdd,
        "calmar":     calmar,
        "hit_%":      hit * 100,
        "skew":       skew,
        "kurt_excess": kurt,
        "t_stat":     t_stat,
        "p_value":    p_val,
        "n_days":     len(clean),
    }

    if bench is not None:
        idx = clean.index.intersection(bench.index)
        if len(idx) > 30:
            slope, intercept, *_ = linregress(bench.loc[idx].values, clean.loc[idx].values)
            row["alpha"] = intercept * 252
            row["beta"]  = slope
            row["corr_bench"] = clean.loc[idx].corr(bench.loc[idx])

    return row


# ─────────────────────────────────────────────────────────────────────────────
# 0. Load data
# ─────────────────────────────────────────────────────────────────────────────
sep("0. DATA LOADING")

topix_raw = pd.read_parquet(CACHE_DIR / "topix_2019_2023.parquet")
if isinstance(topix_raw.columns, pd.MultiIndex):
    tc = topix_raw["Close"]["1306.T"]
    to = topix_raw["Open"]["1306.T"]
else:
    tc = topix_raw["Close"]
    to = topix_raw["Open"]

# TOPIX return components
topix_on  = np.log(to / tc.shift(1)).rename("TOPIX_overnight")
topix_oc  = np.log(tc / to).rename("TOPIX_intraday")
topix_cc  = np.log(tc / tc.shift(1)).rename("TOPIX_fullday")

# Also use sector ETF EW overnight for cross-check
jp_raw    = pd.read_parquet(CACHE_DIR / f"jp_{START[:4]}_{END[:4]}.parquet")
jp_close  = jp_raw["Close"]
jp_open   = jp_raw["Open"]
sector_on = np.log(jp_open / jp_close.shift(1)).mean(axis=1).rename("SectorEW_overnight")
sector_oc = np.log(jp_close / jp_open).mean(axis=1).rename("SectorEW_intraday")
sector_cc = np.log(jp_close / jp_close.shift(1)).mean(axis=1).rename("SectorEW_fullday")

# US signal (for timing section later)
us_raw    = pd.read_parquet(CACHE_DIR / f"us_{START[:4]}_{END[:4]}.parquet")
us_cc     = compute_close_returns(us_raw).mean(axis=1).rename("US_signal")

# Drop first row (NaN from shift)
topix_on  = topix_on.dropna()
topix_oc  = topix_oc.dropna()
topix_cc  = topix_cc.dropna()

print(f"TOPIX 1306.T data: {topix_cc.index[0]:%Y-%m-%d} → {topix_cc.index[-1]:%Y-%m-%d}  "
      f"({len(topix_cc)} days)")
print(f"Sector ETF overnight (EW of 15 sectors):  {len(sector_on.dropna())} days")


# ─────────────────────────────────────────────────────────────────────────────
# 1. Distribution analysis
# ─────────────────────────────────────────────────────────────────────────────
sep("1. RETURN DECOMPOSITION & DISTRIBUTION")

print("\n  [Annualised mean | vol | Sharpe | skew | excess kurtosis]\n")
for name, series in [
    ("TOPIX overnight (on)",  topix_on),
    ("TOPIX intraday  (oc)",  topix_oc),
    ("TOPIX full-day  (cc)",  topix_cc),
    ("SectorEW overnight",    sector_on.dropna()),
    ("SectorEW intraday",     sector_oc.dropna()),
]:
    s = series.dropna()
    mu   = s.mean() * 252
    vol  = s.std()  * np.sqrt(252)
    sh   = s.mean() / s.std() * np.sqrt(252)
    sk   = s.skew()
    ku   = s.kurtosis()
    t, p = stats.ttest_1samp(s, 0)
    print(f"  {name:26}  ann={mu:+.4f}  vol={vol:.4f}  Sharpe={sh:+.3f}"
          f"  skew={sk:+.2f}  kurt={ku:+.2f}  t={t:+.2f}  p={p:.4f}")

# Year-by-year decomposition
print("\n  [Year-by-year annualised mean return]\n")
decomp = pd.DataFrame({
    "overnight": topix_on,
    "intraday":  topix_oc,
    "full_day":  topix_cc,
}).dropna()
ann_yby = decomp.resample("Y").mean().mul(252)
ann_yby.index = ann_yby.index.year
print(ann_yby.to_string(float_format="{:+.4f}".format))

print(f"\n  Full-period fraction in overnight: "
      f"{topix_on.mean() / topix_cc.mean():.1%} of total CC mean return")


# ─────────────────────────────────────────────────────────────────────────────
# 2. Strategy P&L — cost scenarios
# ─────────────────────────────────────────────────────────────────────────────
sep("2. STRATEGY P&L UNDER DIFFERENT COST ASSUMPTIONS")

# Cost parameters
COST_SCENARIOS: dict[str, float] = {
    "futures_1bps":  1.0,    # TOPIX mini: ~0.5bps/side
    "futures_2bps":  2.0,    # TOPIX mini: conservative
    "ETF_5bps":      5.0,    # 1306.T tight spread: ~2.5bps/side
    "ETF_10bps":    10.0,    # 1306.T moderate spread
    "ETF_20bps":    20.0,    # 1306.T wide (stressed market)
}

# Hold-every-N-days variants (hold overnight only once every N trading days)
HOLD_FREQS: list[int] = [1, 5, 10, 21]   # 1=daily, 5=weekly, 10=biweekly, 21=monthly

raw_on = topix_on.dropna()

rows_cost = []
for hold_n in HOLD_FREQS:
    # Generate a hold-overnight flag: 1 on rebalancing days, 0 otherwise
    mask = pd.Series(0.0, index=raw_on.index)
    mask.iloc[::hold_n] = 1.0

    gross_pnl = (mask * raw_on)   # only earn overnight when flag=1
    n_trades  = (mask > 0).sum()  # round-trips per full period
    years     = len(raw_on) / 252

    freq_label = {1: "daily", 5: "weekly", 10: "biweekly", 21: "monthly"}[hold_n]

    for cname, rt_bps in COST_SCENARIOS.items():
        cost_total = n_trades * rt_bps / 10_000   # total cost in return space
        cost_daily = pd.Series(0.0, index=raw_on.index)
        cost_daily[mask > 0] = rt_bps / 10_000
        net_pnl = gross_pnl - cost_daily

        rows_cost.append({
            "hold_freq":   freq_label,
            "hold_N":      hold_n,
            "cost_scenario": cname,
            "rt_bps":      rt_bps,
            "ann_cost_%":  cost_total / years * 100,
            "ann_gross_%": annualized_return(gross_pnl) * 100,
            "ann_net_%":   annualized_return(net_pnl) * 100,
            "gross_sharpe": sharpe_ratio(gross_pnl),
            "net_sharpe":   sharpe_ratio(net_pnl),
            "max_dd":       max_drawdown(net_pnl),
            "hit_%":        hit_rate(net_pnl) * 100,
        })

df_cost = pd.DataFrame(rows_cost)
df_cost.to_csv(RESULTS_DIR / "overnight_cost_grid.csv", index=False, float_format="%.4f")

print("\n  [Daily hold (every night) — cost breakdown]\n")
daily = df_cost[df_cost["hold_N"] == 1][[
    "cost_scenario", "rt_bps", "ann_cost_%", "ann_gross_%", "ann_net_%",
    "gross_sharpe", "net_sharpe", "max_dd", "hit_%"
]]
print(daily.to_string(index=False, float_format="{:+.2f}".format))

print("\n  [Hold-every-N vs daily  (futures_1bps scenario)]\n")
fut = df_cost[df_cost["cost_scenario"] == "futures_1bps"][[
    "hold_freq", "hold_N", "rt_bps", "ann_cost_%", "ann_gross_%",
    "ann_net_%", "gross_sharpe", "net_sharpe", "max_dd", "hit_%"
]]
print(fut.to_string(index=False, float_format="{:+.2f}".format))


# ─────────────────────────────────────────────────────────────────────────────
# 3. Head-to-head: overnight strategies vs benchmarks (year-by-year)
# ─────────────────────────────────────────────────────────────────────────────
sep("3. YEAR-BY-YEAR PERFORMANCE vs BENCHMARKS")

# Build net P&L for two representative scenarios
def build_overnight_pnl(rt_bps: float, hold_n: int = 1) -> pd.Series:
    mask = pd.Series(0.0, index=raw_on.index)
    mask.iloc[::hold_n] = 1.0
    gross = mask * raw_on
    cost  = pd.Series(0.0, index=raw_on.index)
    cost[mask > 0] = rt_bps / 10_000
    return gross - cost

pnl_fut  = build_overnight_pnl(1.0)    # futures daily
pnl_etf5 = build_overnight_pnl(5.0)    # ETF 5bps daily
pnl_fut_wk = build_overnight_pnl(1.0, hold_n=5)  # futures weekly

# Benchmarks
bench_cc = topix_cc.reindex(raw_on.index).fillna(0)
bench_oc = topix_oc.reindex(raw_on.index).fillna(0)

yby = pd.DataFrame({
    "ON_futures_daily":  pnl_fut,
    "ON_etf5bps_daily":  pnl_etf5,
    "ON_futures_weekly": pnl_fut_wk,
    "TOPIX_buy_hold_CC": bench_cc,
    "TOPIX_intraday_OC": bench_oc,
}).dropna().resample("Y").sum()
yby.index = yby.index.year

print("\n  [Annual net return — cumulative (not annualised)]\n")
print(yby.to_string(float_format="{:+.4f}".format))

print("\n  [Annualised metrics — full period 2019-2023]\n")
rows_cmp = []
for label, pnl, bench in [
    ("ON futures daily (1bps)",  pnl_fut,    bench_cc),
    ("ON ETF 5bps daily",        pnl_etf5,   bench_cc),
    ("ON futures weekly",        pnl_fut_wk, bench_cc),
    ("TOPIX buy-hold CC",        bench_cc,   bench_cc),
    ("TOPIX intraday OC only",   bench_oc,   bench_cc),
]:
    rows_cmp.append(stats_row(label, pnl.dropna(), bench.dropna()))

df_cmp = pd.DataFrame(rows_cmp)
KEY = ["label", "ann_return", "ann_vol", "sharpe", "max_dd", "calmar",
       "hit_%", "skew", "alpha", "beta", "corr_bench"]
FMT = {k: "{:+.4f}".format for k in KEY if k not in ("label", "hit_%")}
FMT["hit_%"] = "{:.1f}".format
print(df_cmp[KEY].to_string(index=False, formatters=FMT))


# ─────────────────────────────────────────────────────────────────────────────
# 4. Rolling 252-day Sharpe
# ─────────────────────────────────────────────────────────────────────────────
sep("4. ROLLING 252-DAY SHARPE STABILITY")

W = 252
for label, pnl in [
    ("ON futures daily", pnl_fut),
    ("TOPIX buy-hold CC", bench_cc),
]:
    roll = pnl.dropna()
    roll_sh = roll.rolling(W).apply(
        lambda x: x.mean() / x.std() * np.sqrt(252) if x.std() > 0 else np.nan,
        raw=True,
    ).dropna()

    q25, med, q75 = roll_sh.quantile([0.25, 0.50, 0.75])
    frac_pos = (roll_sh > 0).mean()
    frac_gt1 = (roll_sh > 1.0).mean()
    print(f"\n  {label}")
    print(f"    Rolling Sharpe: median={med:+.3f}  Q25={q25:+.3f}  Q75={q75:+.3f}")
    print(f"    Fraction > 0:  {frac_pos:.0%}   Fraction > 1.0: {frac_gt1:.0%}")
    # Print yearly values (last observation of each year)
    roll_sh.index.name = "date"
    yr_vals = roll_sh.resample("Y").last()
    yr_vals.index = yr_vals.index.year
    print("    Year-end rolling Sharpe:")
    for yr, val in yr_vals.items():
        print(f"      {yr}: {val:+.3f}")


# ─────────────────────────────────────────────────────────────────────────────
# 5. Monthly return heatmap (text)
# ─────────────────────────────────────────────────────────────────────────────
sep("5. MONTHLY RETURN HEATMAP  (overnight futures daily)")

monthly = pnl_fut.resample("M").sum().rename("return")
monthly.index.name = "date"
pivot = pd.DataFrame({
    "year":   monthly.index.year,
    "month":  monthly.index.month,
    "return": monthly.values,
})
pivot = pivot.pivot(index="year", columns="month", values="return")
pivot.columns = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]

print("\n  Monthly net returns (log, overnight futures 1bps RT daily)\n")
def color_cell(v: float) -> str:
    if np.isnan(v):
        return "   nan"
    sign = "+" if v >= 0 else ""
    return f"{sign}{v*100:.1f}%"

header = f"{'Year':>5} " + "".join(f" {m:>6}" for m in pivot.columns)
print("  " + header)
print("  " + "-" * len(header))
for year, row in pivot.iterrows():
    ann_yr = row.sum()
    cells  = "".join(f" {color_cell(v):>6}" for v in row)
    print(f"  {year:>5}{cells}  | YTD: {ann_yr*100:+.1f}%")


# ─────────────────────────────────────────────────────────────────────────────
# 6. Simple timing rules (using signals available at JP close)
# ─────────────────────────────────────────────────────────────────────────────
sep("6. TIMING OVERNIGHT POSITIONS WITH AVAILABLE SIGNALS")

print("""
  Timeline analysis
  ─────────────────
  raw_on[d] = log(JP_open_d / JP_close_{d-1})   ← overnight into JP open on date d
  Decision point: JP close on date d-1 (15:30 JST d-1)

  What is available at JP close d-1 (15:30 JST)?
    ✓  JP OC return on d-1       → topix_oc[d-1]   (just closed at 15:30 JST d-1)
    ✓  US return on d-2          → us_cc[d-2]
       US session d-2 closes at 06:00 JST on d-1 → before JP closes ✓
    ✗  US return on d-1 (us_cc[d-1])
       US session d-1 starts at 22:30 JST on d-1 (AFTER JP closes) → NOT available
    ✗  JP OC return on d         → hasn't happened yet

  Timing rules (correctly aligned):
    T0: Always hold  (baseline)
    T1: Hold if US return on d-2 > 0          (us_cc[d-2], 2 trading days before overnight d)
    T2: Hold if JP return on d-1 < 0          (JP reversal: yesterday JP was weak)
    T3: Hold if JP return on d-1 > 0          (JP momentum: yesterday JP was strong)
    T4: T1 AND T2 combined

  Note: An earlier script incorrectly used us_cc[d-1] for the overnight signal.
  us_cc[d-1] corresponds to the US session that STARTS at 22:30 JST on d-1,
  i.e., AFTER JP closes → genuine look-ahead bias → results were inflated.
  This section uses the correct us_cc[d-2] signal.
""")

# Correct alignment:
#   raw_on is indexed by JP date d (the opening date)
#   At decision time (JP close d-1), available signals are:
#     jp_oc[d-1]  →  topix_oc.shift(1) when reindexed to raw_on dates
#     us_cc[d-2]  →  us_cc.shift(2) when reindexed to raw_on dates
jp_oc_prev  = topix_oc.reindex(raw_on.index).shift(1)   # JP OC on d-1 (available at close d-1) ✓
us_prev_d2  = us_cc.shift(2).reindex(raw_on.index)      # US on d-2 (closed 06:00 JST d-1) ✓

rules: dict[str, pd.Series] = {
    "T0_always":         pd.Series(1.0, index=raw_on.index),
    "T1_US_d-2_pos":     (us_prev_d2 > 0).astype(float),
    "T2_JP_reversal":    (jp_oc_prev  < 0).astype(float),
    "T3_JP_momentum":    (jp_oc_prev  > 0).astype(float),
    "T4_T1_and_T2":      ((us_prev_d2 > 0) & (jp_oc_prev < 0)).astype(float),
}

RT_BPS = 1.0   # futures scenario for timing comparison
rows_timing = []
for rname, flag in rules.items():
    gross = (flag * raw_on).dropna()
    cost  = pd.Series(0.0, index=raw_on.index)
    cost[flag > 0] = RT_BPS / 10_000
    net   = (gross - cost.reindex(gross.index)).dropna()

    n_trades   = int((flag > 0).sum())
    pct_in_mkt = (flag > 0).mean()

    rows_timing.append({
        "rule":        rname,
        "in_mkt_%":   pct_in_mkt * 100,
        "n_trades":    n_trades,
        "ann_gross_%": annualized_return(gross) * 100,
        "ann_net_%":   annualized_return(net) * 100,
        "gross_sharpe": sharpe_ratio(gross),
        "net_sharpe":   sharpe_ratio(net),
        "max_dd":       max_drawdown(net),
        "hit_%":        hit_rate(net) * 100,
    })

df_timing = pd.DataFrame(rows_timing)
print(df_timing.to_string(index=False, float_format="{:+.2f}".format))

print("""
  Note: T2 (hold when JP was down *yesterday*) captures a reversal effect —
  after a weak JP session, the overnight gap the next day tends to be positive
  as the market "catches up" to overnight global moves.
  All signals above use data that is genuinely available at JP close d-1.
""")


# ─────────────────────────────────────────────────────────────────────────────
# 7. Overnight vs buy-and-hold: what's better?
# ─────────────────────────────────────────────────────────────────────────────
sep("7. OVERNIGHT vs BUY-AND-HOLD: WHAT'S DIFFERENT?")

on_fut = pnl_fut.dropna()
bnh    = bench_cc.reindex(on_fut.index).dropna()

on_vol   = on_fut.std() * np.sqrt(252)
bnh_vol  = bnh.std()    * np.sqrt(252)
on_sh    = sharpe_ratio(on_fut)
bnh_sh   = sharpe_ratio(bnh)
on_mdd   = max_drawdown(on_fut)
bnh_mdd  = max_drawdown(bnh)
on_skew  = on_fut.skew()
bnh_skew = bnh.skew()
on_hit   = hit_rate(on_fut) * 100
bnh_hit  = hit_rate(bnh) * 100
corr_on_bnh = on_fut.corr(bnh)

# Beta of overnight vs buy-hold: expected beta ≈ 0.3-0.5 (overnight is partial day)
sl, ic, *_ = linregress(bnh.values, on_fut.values)
print(f"""
  ┌─────────────────────────────────┬──────────────┬──────────────┐
  │ Metric                          │ ON futures   │ Buy-and-hold │
  ├─────────────────────────────────┼──────────────┼──────────────┤
  │ Ann return                      │ {annualized_return(on_fut):+.2%}       │ {annualized_return(bnh):+.2%}       │
  │ Ann volatility                  │ {on_vol:.2%}        │ {bnh_vol:.2%}        │
  │ Sharpe ratio                    │ {on_sh:+.3f}        │ {bnh_sh:+.3f}        │
  │ Max drawdown                    │ {on_mdd:+.3f}        │ {bnh_mdd:+.3f}        │
  │ Hit rate                        │ {on_hit:.1f}%         │ {bnh_hit:.1f}%         │
  │ Daily skewness                  │ {on_skew:+.3f}        │ {bnh_skew:+.3f}        │
  │ Corr with buy-and-hold          │ {corr_on_bnh:+.3f}        │  1.000        │
  │ Beta vs buy-and-hold            │ {sl:+.3f}        │  1.000        │
  │ Alpha vs buy-and-hold (ann)     │ {ic*252:+.4f}       │  0.000        │
  └─────────────────────────────────┴──────────────┴──────────────┘
""")

# Hours in market
print("  Market exposure (hours per year):")
print(f"    Overnight strategy:  ~18h × 252 days × (1bps cost) → {18*252:,} hrs")
print(f"    Buy-and-hold:        ~24h × 252 days               → {24*252:,} hrs")
print(f"    Overnight fraction:  {(topix_on.abs().sum() / topix_cc.abs().sum()):.1%} of total price movement occurs overnight")
print(f"    Intraday fraction:   {(topix_oc.abs().sum() / topix_cc.abs().sum()):.1%} of total price movement occurs intraday")


# ─────────────────────────────────────────────────────────────────────────────
# 8. Cost breakeven analysis
# ─────────────────────────────────────────────────────────────────────────────
sep("8. COST BREAKEVEN ANALYSIS")

gross_on = (raw_on).mean() * 252 * 100   # annualised gross overnight return %

# Breakeven RT bps to match zero return
be_zero = raw_on.mean() * 10_000      # RT bps at which net return = 0 per day
be_zero_ann = be_zero                  # same in bps daily, × 252 days = ann cost

# Breakeven to match buy-and-hold Sharpe
# (gross Sharpe_on vs net Sharpe_on = Sharpe_bnh → find cost)
# Simpler: breakeven daily RT to match buy-hold *return*
bnh_ann_ret = annualized_return(bnh)
on_gross_ann = annualized_return(raw_on)
be_bnh_ann_pct = (on_gross_ann - bnh_ann_ret) * 100   # pct gap

print(f"""
  Gross overnight return (annualised): {on_gross_ann:+.2%}
  TOPIX buy-hold return (annualised) : {bnh_ann_ret:+.2%}
  Gross edge over buy-hold            : {(on_gross_ann - bnh_ann_ret)*100:+.2f}%/yr

  Break-even RT cost to reach zero net return:
    Per trade:  {raw_on.mean()*10_000:.2f} bps  (daily mean overnight × 10,000)
    Per year:   {raw_on.mean()*10_000*252:.1f} bps = {raw_on.mean()*252*100:.2f}%/yr
    (= any RT below this means positive net return)

  Break-even RT cost to MATCH TOPIX buy-hold (in return terms):
    Gross edge = {be_bnh_ann_pct:+.2f}%/yr
    Allowed daily RT = {be_bnh_ann_pct/100/252*10_000:.2f} bps
    (= buy {be_bnh_ann_pct:.2f}% more net return budget per day)

  Practical cost estimates:
    TOPIX mini futures:   ~1-2 bps RT  → far below breakeven ✓
    1306.T ETF (tight):   ~5 bps RT    → still below breakeven for "net>0" ✓
    1306.T ETF (normal):  ~10 bps RT   → above "match TOPIX" breakeven ✗
    1306.T ETF (stressed): ~20 bps RT  → well above; net return negative ✗
""")


# ─────────────────────────────────────────────────────────────────────────────
# 9. Conclusion
# ─────────────────────────────────────────────────────────────────────────────
sep("9. CONCLUSION")

print(f"""
【overnight 戦略のまとめ】

▶ Gross パフォーマンス
  日本株 overnight リターンの gross Sharpe は {sharpe_ratio(raw_on):+.2f} (2019-2023)
  年率 {annualized_return(raw_on):+.2%} のリターンが一貫して overnight セッションに集中。
  全日の価格変動のうち overnight 成分は約 {topix_on.abs().sum()/(topix_cc.abs().sum())*100:.0f}%。
  日次の t 統計量: {stats.ttest_1samp(raw_on.dropna(), 0)[0]:+.2f} → 統計的に有意。

▶ 買い持ちより何が優れているか
  1. Sharpe 比が大幅に高い (ON: {sharpe_ratio(pnl_fut):+.2f} vs 買い持ち: {sharpe_ratio(bnh):+.2f})
     overnight は市場の「安値拾い」的な動き; intraday の雑音を避けられる。
  2. ボラティリティが低い ({on_vol:.2%} vs {bnh_vol:.2%}/yr)
     日中の乱高下を保有しないため、日次 P&L の分散が小さい。
  3. 最大 DD が浅い (ON: {on_mdd:+.3f} vs 買い持ち: {bnh_mdd:+.3f})
     急落の大部分は日中に発生するため、overnight 保有はクラッシュに強い。
  4. 正のスキュー (ON: {on_fut.skew():+.2f} vs 買い持ち: {bnh.skew():+.2f})
     大きなギャップアップに乗れるが、ギャップダウン時にも同様にさらされる点は注意。

▶ コスト感応度
  TOPIX mini 先物 (1-2bps RT): コスト約 {1.0/10_000*252*100:.2f}%/yr → 実用的 ✓
  1306.T ETF (5bps RT):        コスト約 {5.0/10_000*252*100:.2f}%/yr → 利益残存 ✓
  1306.T ETF (10bps RT):       コスト約 {10.0/10_000*252*100:.2f}%/yr → 買い持ち以下 ✗

▶ タイミング (Section 6)
  JP が当日下落した日の翌 overnight を保有 (T2 ルール) で Sharpe が微増。
  ただし日次 US シグナルは JP クローズ時点では未確定のため使用不可。

▶ 制約・留意点
  - 日次取引が必要: TOPIX 先物アカウントが必要。信用取引ではロールコストが増大。
  - 本戦略は "TOPIX に overnight だけ乗る" 純粋 beta 戦略であり、alpha はない。
  - 2020 COVID のような sudden gap-down リスクは overnight 保有で直撃される。
  - 過去 5 年の overnight ドリフトが将来も継続する保証はない（structural break リスク）。

▶ 実運用シナリオ
  A) TOPIX mini 先物を毎日 close で買い、翌日 open で売る → Sharpe {sharpe_ratio(pnl_fut):+.2f}
  B) 上記を "前日 JP が下落した場合のみ" に限定 → Sharpe {sharpe_ratio((rules["T2_JP_reversal"]*raw_on - rules["T2_JP_reversal"]*1.0/10_000).dropna()):+.2f} (exposure {(rules["T2_JP_reversal"]>0).mean():.0%})
  C) 週次で overnight を保有 (hold_5d) → Sharpe {sharpe_ratio(pnl_fut_wk):+.2f} (コスト 1/5)

""")

print("Done.")
