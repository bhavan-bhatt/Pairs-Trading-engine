# NSE Financial Sector Pairs Trading Engine

Production-grade statistical arbitrage engine for the NSE financial sector (banks, NBFCs, fin-services). Discovers cointegrated pairs, estimates time-varying hedge ratios via Kalman filter, generates OU half-life calibrated z-score signals, and backtests with Indian market frictions.

## Quick Start

```bash
cd Pairs-Trading-engine
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
make data          # fetch 25 financial symbols + Bank Nifty
make screen        # cointegration screen (300 pairs)
make sweep         # parameter grid search → strategy_params_tuned.yaml
make backtest      # walk-forward OOS backtest (v2)
make report        # generate HTML tearsheet
make test          # run pytest suite
make pipeline      # full end-to-end run
```

## Architecture

```
config/          YAML-driven parameters (strategy_params.yaml v2)
src/pairs_trading/
  data/          loader, validator, coverage filtering
  stats/         stationarity, cointegration (Holm-corrected), OU process
  filters/       Kalman hedge ratio, pair quality gates (BOCPD, HMM, stability)
  signals/       half-life calibrated z-scores + momentum filter
  execution/     Indian STT/GST costs, slippage
  portfolio/     vol-target sizing, risk controls
  backtest/      share-based engine, walk-forward with ML filters
  ml/            HMM regime, BOCPD, meta-labeling
  analytics/     Sharpe, DSR, beta, IR, attribution
  viz/           Plotly HTML tearsheet with PRD criteria
scripts/         01–06 pipeline scripts
tests/           unit tests + PRD validation
```

## Universe (25 tickers)

**Private banks:** HDFCBANK, ICICIBANK, KOTAKBANK, AXISBANK, INDUSINDBK

**PSU / mid-cap banks:** SBIN, BANKBARODA, PNB, FEDERALBNK, IDFCFIRSTB, AUBANK, BANDHANBNK, CANBK, UNIONBANK, RBLBANK

**NBFCs / fin-services:** BAJFINANCE, CHOLAFIN, M&MFIN, SHRIRAMFIN, BAJAJFINSV, LICHSGFIN, PFC, REC

## v2 Improvements (Resume Highlights)

| Feature | Description |
|---------|-------------|
| Holm-corrected screening | Multiple-testing correction across 300 pair combinations |
| Rolling stability gate | Only trade pairs cointegrated in ≥70% of rolling 1Y windows |
| BOCPD filter | Bayesian change-point detection halts broken relationships |
| HMM regime filter | 3-state Gaussian HMM blocks entries in crisis regimes |
| Share-based backtest | Realistic leg-level PnL with Indian delivery costs |
| Parameter sweep | Grid search over entry/exit thresholds with OOS selection |
| Walk-forward folds | 8 expanding OOS folds with per-fold Sharpe reporting |
| PRD tearsheet | 6-criteria validation, before/after, gross/net attribution |

## PRD Success Criteria

1. OOS Sharpe ≥ 1.2 (post-cost, active days)
2. Max drawdown < 12%
3. Deflated Sharpe > 0 (Bailey & López de Prado)
4. Post-cost positive edge
5. ≥ 2 robust pairs selected
6. Walk-forward Sharpe std < 0.6

## Pipeline

```bash
python scripts/01_fetch_data.py       # → data/interim/panel_adj_close.parquet
python scripts/02_screen_pairs.py     # → data/processed/pair_screening.parquet
python scripts/06_parameter_sweep.py  # → config/strategy_params_tuned.yaml
python scripts/03_run_backtest.py     # → data/processed/backtest_metrics.json
python scripts/04_train_regime_model.py
python scripts/05_generate_report.py  # → reports/tearsheets/banking_statarb_tearsheet.html
pytest tests/ -v
```

## Resume Bullet Points

- Built end-to-end NSE financial sector stat-arb engine with walk-forward OOS validation across 25 stocks and 300 pair combinations
- Implemented Kalman dynamic hedge ratios, OU half-life calibrated z-scores, and Holm-corrected cointegration screening
- Integrated ML layer: HMM regime detection, BOCPD structural break filter, and triple-barrier meta-labeling
- Modeled Indian market frictions (STT asymmetry, GST, stamp duty) in share-based backtest with vol-target sizing
- Generated publication-quality Plotly tearsheet with PRD criteria, beta/IR vs Bank Nifty, and gross/net attribution

## References

- Engle & Granger (1987) — cointegration
- Hamilton (1994) Ch. 13 — Kalman filter
- Adams & MacKay (2007) — BOCPD
- Bailey & López de Prado (2014) — deflated Sharpe
- López de Prado (2018) — triple-barrier labeling
