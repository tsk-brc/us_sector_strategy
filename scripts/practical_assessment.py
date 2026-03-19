"""Practical implementation assessment.

Sections
--------
1. JP sector ETF characteristics  (volume, spread proxy, tick size)
2. Short-selling feasibility per ETF
3. Conservative cost scenarios     (spread + slippage + borrow)
4. Alternative strategies when short-only is not feasible

Usage
-----
    python scripts/practical_assessment.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from us_sector_strategy.backtest.engine import (
    BacktestConfig,
    compute_turnover,
    walk_forward_backtest,
)
from us_sector_strategy.backtest.position_rules import (
    apply_direction_filter,
    hold_days_positions,
)
from us_sector_strategy.data.fetcher import JP_SECTOR_ETFS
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


def sep(title: str, w: int = 72) -> None:
    print(f"\n{'=' * w}\n{title}\n{'=' * w}")


# ──────────────────────────────────────────────────────────────────────────────
# Load cached data
# ──────────────────────────────────────────────────────────────────────────────
jp_raw = pd.read_parquet(CACHE_DIR / f"jp_{START[:4]}_{END[:4]}.parquet")
us_raw = pd.read_parquet(CACHE_DIR / f"us_{START[:4]}_{END[:4]}.parquet")


# ──────────────────────────────────────────────────────────────────────────────
# Helper: Roll (1984) spread estimator
# ──────────────────────────────────────────────────────────────────────────────

def roll_spread_bps(close: pd.Series) -> float:
    """Estimate bid-ask half-spread via Roll (1984) and convert to bps.

    S = 2 * sqrt(-Cov(ΔP_t, ΔP_{t-1}))  if Cov < 0, else 0.
    Returns the round-trip spread as basis points of average price.
    """
    diff = close.dropna().diff().dropna()
    cov  = diff.cov(diff.shift(1))
    if cov >= 0 or np.isnan(cov):
        return np.nan
    half_spread_price = np.sqrt(-cov)  # price units
    spread_rt_bps     = 2 * half_spread_price / close.mean() * 10_000
    return spread_rt_bps


def tick_size_yen(price: float) -> int:
    """TSE tick size rule (2022 price range bands)."""
    if   price <    500: return  1
    elif price <  1_000: return  1
    elif price <  3_000: return  1
    elif price <  5_000: return  5
    elif price < 10_000: return 10
    elif price < 50_000: return 50
    else:                return 100


# ──────────────────────────────────────────────────────────────────────────────
# 1. ETF characteristics
# ──────────────────────────────────────────────────────────────────────────────
sep("1. JP SECTOR ETF CHARACTERISTICS  (2019-2023 average)")

close_df  = jp_raw["Close"]
volume_df = jp_raw["Volume"]

rows = []
for ticker, sector in JP_SECTOR_ETFS.items():
    if ticker not in close_df.columns:
        continue
    cl  = close_df[ticker].dropna()
    vol = volume_df[ticker].dropna()

    avg_close       = cl.mean()
    avg_vol_shares  = vol.mean()
    avg_vol_yen_M   = (vol * cl).mean() / 1_000_000   # millions ¥/day

    tick            = tick_size_yen(avg_close)
    min_spread_bps  = tick / avg_close * 10_000 * 2   # round-trip
    roll_bps        = roll_spread_bps(cl)

    zero_vol_days   = (vol == 0).sum()
    zero_pct        = zero_vol_days / len(vol) * 100

    rows.append({
        "ticker":        ticker,
        "sector":        sector[:30],
        "avg_close_¥":   round(avg_close, 0),
        "avg_vol_¥M/d":  round(avg_vol_yen_M, 1),
        "zero_vol_%":    round(zero_pct, 1),
        "min_spread_bps":round(min_spread_bps, 1),
        "roll_spread_bps":round(roll_bps, 1) if not np.isnan(roll_bps) else "n/a",
    })

etf_df = pd.DataFrame(rows).set_index("ticker")
print(etf_df.to_string())

# ──────────────────────────────────────────────────────────────────────────────
# 2. Short-selling feasibility
# ──────────────────────────────────────────────────────────────────────────────
sep("2. SHORT-SELLING FEASIBILITY ASSESSMENT")

print("""
Institutional context (Japan)
─────────────────────────────
• 信用売り (margin short): available only for 貸借銘柄 (Exchange Designated
  Margin Securities). Very few NEXT FUNDS sector ETFs are on this list.
• SBL (Securities Borrowing & Lending): available via prime-brokerage
  (institutional only). Supply is thin for small AUM ETFs.
• 逆日歩 (gyaku-hibu): additional fee levied when short demand > lendable
  supply in the exchange margin system. Can reach several % per day.
  Only relevant for 貸借 route; SBL uses negotiated fixed borrow rates.

Feasibility scoring (based on avg daily turnover)
""")

feas_rows = []
for ticker, sector in JP_SECTOR_ETFS.items():
    if ticker not in close_df.columns:
        continue
    vol_yen = (volume_df[ticker].dropna() * close_df[ticker].dropna()).mean() / 1e6
    zero_pct = (volume_df[ticker] == 0).mean() * 100

    # Heuristic tiers based on turnover
    if vol_yen >= 500:
        short_avail   = "YES — retail margin + SBL"
        borrow_est    = "~0.3–1.0 %/yr"
        gyaku_risk    = "LOW"
        practical     = "Feasible"
    elif vol_yen >= 100:
        short_avail   = "LIKELY — SBL only"
        borrow_est    = "~1.0–2.5 %/yr"
        gyaku_risk    = "MEDIUM"
        practical     = "Proceed with caution"
    elif vol_yen >= 10:
        short_avail   = "DIFFICULT — SBL, thin supply"
        borrow_est    = "~2.5–5.0 %/yr (negotiated)"
        gyaku_risk    = "HIGH if margin route"
        practical     = "Institutional only"
    else:
        short_avail   = "NOT FEASIBLE"
        borrow_est    = "Unknown / very high"
        gyaku_risk    = "EXTREME"
        practical     = "Do not short"

    feas_rows.append({
        "ticker":       ticker,
        "sector":       sector[:28],
        "¥M/day":       round(vol_yen, 1),
        "zero_vol%":    round(zero_pct, 1),
        "short_avail":  short_avail,
        "borrow_est":   borrow_est,
        "practical":    practical,
    })

feas_df = pd.DataFrame(feas_rows).set_index("ticker")
print(feas_df.to_string())

print("""
Spread estimation notes
───────────────────────
• Roll estimator uses daily close returns — gives a lower bound on spread
  (actual intraday spread is wider, especially for low-vol ETFs).
• For zero-volume days, spread is effectively ∞ (no market).
• Minimum spread = 2 × tick_size / price is the hard floor under TSE rules.

Borrow cost notes
─────────────────
• Japan SBL borrow rates are negotiated bilaterally; no public benchmark.
• General-collateral (GC) ETF borrow: ~0.3–0.5 %/yr for liquid ETFs.
• Specialty/hard-to-borrow: negotiated, easily 2–5 %/yr; can spike higher.
• 逆日歩 via the exchange margin route: published daily by JSCC, ranges
  from ¥0 to several hundred ¥ per 100 shares per day (i.e., potentially
  several % per year). Unpredictable and can dominate P&L.
• Conservative assumption for illiquid sector ETFs: 3–5 %/yr.
""")


# ──────────────────────────────────────────────────────────────────────────────
# 3. Conservative cost scenarios
# ──────────────────────────────────────────────────────────────────────────────
sep("3. CONSERVATIVE COST SCENARIOS  (OLS, hold_5d, short-only)")

# Re-build features
us_ret     = compute_close_returns(us_raw)
jp_oc      = compute_open_to_close_returns(jp_raw)
X_raw, y   = align_signal_and_target(us_ret, jp_oc)
features   = build_feature_matrix(X_raw, lags=[1, 2], rolling_windows=[5], normalize=True)
common     = features.dropna().index.intersection(y.index)
X, y       = features.loc[common], y.loc[common]

cfg = BacktestConfig(
    top_k=3, transaction_cost_bps=99,  # ignored — we apply costs manually
    min_train_periods=MIN_TRAIN, retrain_every=63,
)
_, _, preds = walk_forward_backtest(X, y, config=cfg, model_factory=LinearRegression)
pos_raw  = hold_days_positions(preds, top_k=3, hold_days=5)
positions= apply_direction_filter(pos_raw, "short_only")
ret_oos  = y.loc[positions.index]
gross_pnl = (positions * ret_oos).sum(axis=1)

def compute_detailed_pnl(
    positions: pd.DataFrame,
    returns: pd.DataFrame,
    spread_1way_bps: float,
    slippage_1way_bps: float,
    borrow_pct_yr: float,
) -> pd.Series:
    """
    P&L with three explicit cost components.

    transaction cost = (spread_1way + slippage_1way) * turnover / 10_000
    borrow cost      = borrow_pct_yr / 100 / 252 * |short_exposure| per day

    Note on convention: `compute_turnover` = sum|Δposition|.
    Each unit of turnover represents a one-way trade of that notional.
    So one-way cost = (spread + slippage) bps per unit of turnover.
    """
    gross      = (positions * returns).sum(axis=1)
    turn       = compute_turnover(positions)
    trade_cost = turn * (spread_1way_bps + slippage_1way_bps) / 10_000
    short_exp  = positions.clip(upper=0).abs().sum(axis=1)
    borrow     = short_exp * (borrow_pct_yr / 100 / 252)
    return gross - trade_cost - borrow

# Four scenarios
SCENARIOS = {
    "optimistic":    dict(spread_1way_bps= 5, slippage_1way_bps= 3, borrow_pct_yr=0.5),
    "base":          dict(spread_1way_bps=10, slippage_1way_bps= 5, borrow_pct_yr=1.5),
    "conservative":  dict(spread_1way_bps=20, slippage_1way_bps=10, borrow_pct_yr=3.0),
    "stress":        dict(spread_1way_bps=40, slippage_1way_bps=20, borrow_pct_yr=5.0),
}

print(f"""
Strategy: OLS | hold_5d | short-only
OOS period: {ret_oos.index[0].date()} – {ret_oos.index[-1].date()}
Avg daily turnover: {compute_turnover(positions).mean():.4f}
Avg daily short exposure: {positions.clip(upper=0).abs().sum(axis=1).mean():.4f}

Cost scenarios (one-way spread + one-way slippage + annual borrow on short NAV):
""")

scen_rows = []
for name, params in SCENARIOS.items():
    net = compute_detailed_pnl(positions, ret_oos, **params)
    trade_cost = compute_turnover(positions).mean() * (
        params["spread_1way_bps"] + params["slippage_1way_bps"]) / 10_000 * 252
    borrow_cost = positions.clip(upper=0).abs().sum(axis=1).mean() * (
        params["borrow_pct_yr"] / 100)
    row = {
        "scenario":          name,
        "spread_1way_bps":   params["spread_1way_bps"],
        "slippage_1way_bps": params["slippage_1way_bps"],
        "borrow_%/yr":       params["borrow_pct_yr"],
        "ann_trade_cost%":   round(trade_cost * 100, 2),
        "ann_borrow_cost%":  round(borrow_cost * 100, 2),
        "total_ann_cost%":   round((trade_cost + borrow_cost) * 100, 2),
        "gross_sharpe":      round(sharpe_ratio(gross_pnl), 3),
        "net_sharpe":        round(sharpe_ratio(net), 3),
        "net_ann_ret%":      round(annualized_return(net) * 100, 2),
        "max_dd":            round(max_drawdown(net), 4),
        "hit_%":             round(hit_rate(net) * 100, 2),
    }
    scen_rows.append(row)

scen_df = pd.DataFrame(scen_rows).set_index("scenario")
print(scen_df.to_string())
scen_df.to_csv(RESULTS_DIR / "cost_scenarios.csv", float_format="%.3f")
print(f"\nSaved → results/cost_scenarios.csv")

print("""
Interpretation
──────────────
• "optimistic" : liquid ETF, institutional SBL, tight execution.
• "base"       : semi-liquid ETF, typical institutional SBL; reasonable target.
• "conservative": illiquid ETF, hard-to-borrow; realistic for most NEXT FUNDS
                  sector ETFs.
• "stress"     : worst-case; 逆日歩 spike or very thin borrow supply.
""")

# ──────────────────────────────────────────────────────────────────────────────
# 4. Alternative strategies
# ──────────────────────────────────────────────────────────────────────────────
sep("4. ALTERNATIVE STRATEGIES  (if short-only is not feasible)")

print("""
┌─────────────────────────────────────────────────────────────────────────┐
│ ALT-1  Long-only with signal-gated rotation  [RECOMMENDED]              │
│                                                                         │
│ Idea   : Hold only the predicted top-k JP sectors. Skip sectors with    │
│          negative predicted returns (no position, no cost).             │
│ Pros   : No borrow cost. Works with any retail/institutional account.   │
│          Can use existing buy-side ETF infrastructure.                  │
│ Cons   : Positive net exposure → needs market-risk monitoring.          │
│          Misses the alpha from "correctly predicting losers".           │
│ Cost   : Spread + slippage only; no borrow fee.                        │
└─────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────┐
│ ALT-2  Long JP winner + Short corresponding US sector ETF               │
│        (proxy hedge using liquid US instruments)                        │
│                                                                         │
│ Idea   : Go long predicted JP winners. Hedge via short the equivalent   │
│          US sector ETF (XLK→1625.T, XLF→1615.T, etc.).                 │
│ Pros   : US sector ETFs (XL*) are HIGHLY liquid. Short borrow: 0.1–    │
│          0.3 %/yr, tight spreads (1–3 bps). No JP borrow needed.       │
│ Cons   : Basis risk: JP-US sector correlation ≠ 1. Overnight FX risk.  │
│          Needs cross-border execution.                                  │
│ Cost   : JP leg: ~10–20 bps/trade. US leg: ~2–5 bps/trade + 0.2%/yr.  │
└─────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────┐
│ ALT-3  Short broad JP market (TOPIX ETF 1306.T) as macro hedge          │
│                                                                         │
│ Idea   : Long top-k JP sectors + short equal notional in 1306.T        │
│          (TOPIX ETF, daily volume > ¥200B, liquid, borrowable).        │
│ Pros   : Makes the strategy close to sector-neutral vs TOPIX.          │
│          1306.T borrow is cheap (~0.1–0.3 %/yr) and always available.  │
│ Cons   : Doesn't short the specific predicted-loser sectors. The alpha  │
│          from the short book is largely lost.                           │
│ Cost   : Same JP long cost + 1306.T short: ~3–5 bps/rt + 0.2%/yr.     │
└─────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────┐
│ ALT-4  Target more liquid / larger-AUM JP ETFs                          │
│                                                                         │
│ Idea   : Replace illiquid NEXT FUNDS sector ETFs with TOPIX-sector      │
│          sub-index ETFs or Nikkei-themed ETFs that are more liquid.     │
│ Examples:                                                               │
│   • 1615.T  Banks          → ¥M/day moderate; most liquid in series    │
│   • 1621.T  Pharma         → moderate                                  │
│   • 1622.T  Autos          → moderate                                  │
│   • 1625.T  Electronics    → highest in series                         │
│   Restrict universe to tickers with avg ≥ ¥100M/day.                  │
│ Pros   : Reduces illiquidity risk. More stable borrow supply.           │
│ Cons   : Smaller universe → less diversification, higher IC instability │
└─────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────┐
│ ALT-5  Sector rotation via Nikkei/TOPIX constituent basket              │
│                                                                         │
│ Idea   : Instead of ETFs, use the underlying stocks of each sector.    │
│          Short individual stocks that are hard-to-borrow → much larger  │
│          SBL market for individual stocks in Japan.                     │
│ Pros   : Individual stock borrow is more available and price-discovered │
│ Cons   : Transaction costs multiply (N stocks × 2 legs).               │
│          Requires stock-selection step on top of sector signal.         │
└─────────────────────────────────────────────────────────────────────────┘
""")

# Run Long-only comparison for reference
print("─" * 72)
print("ALT-1 vs Short-only: net Sharpe under conservative cost scenario")
print("─" * 72)

alt_scenarios = {
    "short_only":  apply_direction_filter(pos_raw, "short_only"),
    "long_only":   apply_direction_filter(pos_raw, "long_only"),
    "long_short":  apply_direction_filter(pos_raw, "long_short"),
    "market_neut": apply_direction_filter(pos_raw, "market_neutral"),
}

# Use "base" and "conservative" scenarios
for scen_name, scen_params in [
    ("base (10+5bps, 1.5%borrow)",         SCENARIOS["base"]),
    ("conservative (20+10bps, 3.0%borrow)",SCENARIOS["conservative"]),
]:
    print(f"\n  {scen_name}")
    for strat_name, pos in alt_scenarios.items():
        net = compute_detailed_pnl(pos, y.loc[pos.index], **scen_params)
        gr  = (pos * y.loc[pos.index]).sum(axis=1)
        turn = compute_turnover(pos).mean()
        print(f"    {strat_name:<12}  "
              f"gross Sharpe={sharpe_ratio(gr):+.3f}  "
              f"net Sharpe={sharpe_ratio(net):+.3f}  "
              f"turn={turn:.3f}/day  "
              f"ann_ret={annualized_return(net)*100:+.1f}%")

print(f"""
Summary recommendation
──────────────────────
Given that most NEXT FUNDS sector ETFs have daily volumes below ¥100M
and are not on the TSE 貸借銘柄 list, a pure short-only strategy is
NOT realistically implementable for the full 15-sector universe.

Practical path forward:
  1. Restrict to 4–6 most liquid sectors (avg vol > ¥100M/day).
  2. Implement long-only rotation (ALT-1) as the base strategy.
  3. Add a broad-market hedge via 1306.T short (ALT-3) to reduce beta.
  4. Reserve sector-level shorts only for sectors with confirmed SBL
     availability from a prime broker (requires institutional access).
  5. Run a parallel US-market proxy hedge (ALT-2) for the short alpha.
""")

print("Done.")
