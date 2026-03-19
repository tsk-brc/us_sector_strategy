# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This project implements a quantitative strategy that predicts **Japan sector ETF open-to-close returns** on trading day T using **US sector ETF close-to-close returns** from the prior day (T-1). The edge comes from the time-zone information lag: NYSE closes at ~21:00 UTC (06:00 JST next day), well before TSE opens at 00:00 UTC (09:00 JST).

## Commands

### Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

### Run tests
```bash
pytest                        # all tests
pytest tests/test_metrics.py  # single file
pytest -k test_sharpe         # single test by name
```

### Lint / format
```bash
ruff check src/ tests/
ruff format src/ tests/
```

## Architecture

```
src/us_sector_strategy/
├── data/
│   ├── fetcher.py      # yfinance downloads; defines US_SECTOR_ETFS and JP_SECTOR_ETFS universes
│   └── loader.py       # parquet cache layer (data/raw/); pass refresh=True to re-download
├── preprocessing/
│   └── cleaner.py      # compute_close_returns, compute_open_to_close_returns,
│                       # align_signal_and_target (handles the T → T+1 shift)
├── features/
│   └── builder.py      # lag features, rolling mean/std, winsorize, rolling z-score;
│                       # build_feature_matrix() is the one-shot entry point
├── backtest/
│   └── engine.py       # walk_forward_backtest() with expanding window;
│                       # rank_signal_positions() → long top-k / short bottom-k
└── evaluation/
    └── metrics.py      # sharpe_ratio, max_drawdown, calmar_ratio, hit_rate,
                        # information_coefficient (IC), strategy_report()
```

### Data flow

```
loader.load_us_sectors()  →  cleaner.compute_close_returns()
                          →  cleaner.align_signal_and_target()  ← JP open-to-close returns
                                      ↓
                          features.build_feature_matrix()
                                      ↓
                          backtest.walk_forward_backtest(X, y)
                                      ↓
                          evaluation.strategy_report(pnl, predictions, actuals)
```

### Key alignment convention

`align_signal_and_target()` shifts the US return series forward by 1 day (`us_returns.shift(1)`) before joining with the JP return index. After this operation, row `t` in both `X` and `y` means: *"the US return observable after US close on t-1 predicts the JP open-to-close return on t."*

### Universe

- **US**: 11 SPDR sector ETFs (XLC, XLY, XLP, XLE, XLF, XLV, XLI, XLB, XLRE, XLK, XLU)
- **JP**: 16 NEXT FUNDS sector ETFs on TSE (1615.T – 1630.T)

### Raw data cache

Downloaded data is saved to `data/raw/*.parquet` and excluded from git. Pass `refresh=True` to `loader.load_*()` functions to force a fresh download.

## Testing

Tests live in `tests/` and use only synthetic data (no network). The `tests/test_metrics.py` file covers the evaluation module. Add new test files as `tests/test_<module>.py`.
