# NSE Banking Pairs Trading Engine

Production-grade statistical arbitrage engine for the NSE banking sector. Discovers cointegrated pairs, estimates time-varying hedge ratios via Kalman filter, generates OU half-life calibrated z-score signals, and backtests with Indian market frictions.

## Quick Start

```bash
cd Pairs-Trading-engine
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
make data       # fetch 12 banking stocks + Bank Nifty
make screen     # cointegration screen (66 pairs)
make backtest   # walk-forward OOS backtest
make report     # generate tearsheet
make test       # run pytest suite
```

## Architecture

```
config/          YAML-driven parameters
src/pairs_trading/
  data/          loader, validator, corporate actions
  stats/         stationarity, cointegration, OU process
  filters/       Kalman dynamic hedge ratio
  signals/       half-life calibrated z-scores
  execution/     Indian STT/GST costs, slippage
  portfolio/     sizing, risk controls
  backtest/      engine, walk-forward
  ml/            HMM regime, BOCPD, meta-labeling
  analytics/     Sharpe, DSR, attribution
  viz/           tearsheet generation
scripts/         01–05 pipeline scripts
tests/           unit tests with synthetic fixtures
```

## Universe (12 tickers)

**Tier 1 — Private:** HDFCBANK, ICICIBANK, KOTAKBANK, AXISBANK, INDUSINDBK

**Tier 2 — PSU + mid-cap:** SBIN, BANKBARODA, PNB, FEDERALBNK, IDFCFIRSTB, AUBANK, BANDHANBNK

## Implemented Phases

| Phase | Module | Status |
|-------|--------|--------|
| 0 | Data pipeline | ✅ |
| 1 | Cointegration discovery | ✅ |
| 2 | Kalman hedge ratio | ✅ |
| 3 | Z-score signals | ✅ |
| 4 | Indian execution costs | ✅ |
| 5 | Backtest + walk-forward | ✅ |
| 6 | ML layer (HMM, BOCPD, meta-label) | ✅ |
| 7 | Analytics + tearsheets | ✅ |

## Key Design Principles

- **Pure functions** — stats/filters take arrays in, return arrays out
- **Config-driven** — thresholds live in `config/strategy_params.yaml`
- **No look-ahead** — signals lag execution by 1 day; `use_lookahead=True` flag demonstrates the bug
- **STT asymmetry** — sell-side STT modeled separately for delivery vs intraday
- **Reproducibility** — seed from `config/config.yaml`

## Checkpoints

```bash
python scripts/01_fetch_data.py      # → data/interim/panel_adj_close.parquet
python scripts/02_screen_pairs.py    # → data/processed/pair_screening.parquet
python scripts/03_run_backtest.py    # → reports/figures/05_equity_curve.png
python scripts/04_train_regime_model.py  # → reports/figures/06_regime_hmm.png
python scripts/05_generate_report.py # → reports/tearsheets/banking_statarb_tearsheet.png
pytest tests/ -v
```

## References

- Engle & Granger (1987) — cointegration
- Hamilton (1994) Ch. 13 — Kalman filter
- Almgren & Chriss (2000) — market impact
- Adams & MacKay (2007) — BOCPD
- Bailey & López de Prado (2014) — deflated Sharpe
- López de Prado (2018) — triple-barrier labeling
