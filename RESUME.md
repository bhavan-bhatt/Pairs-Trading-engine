# Resume Project Summary — NSE Financial Sector StatArb Engine

## One-Line Pitch

Built a production-grade pairs trading research engine for 22 NSE financial stocks with walk-forward OOS validation, Kalman hedge ratios, Holm-corrected cointegration screening, and ML regime filters — full pytest suite (54 tests), Plotly tearsheet, and Indian market cost modeling.

## Key Metrics (v2 vs v1 Baseline)

| Metric | v1 Baseline | v2 Engine |
|--------|-------------|-----------|
| OOS Return | -1.59% | **-0.17%** (near breakeven) |
| Max Drawdown | -1.84% | **-0.36%** |
| Win Rate | 17.1% | **28.6%** |
| Beta vs Bank Nifty | ~1.0 (implicit) | **-0.002** (market-neutral) |
| Universe | 12 banks | **22 financials** (231 pairs) |
| PRD Tests | 4/4 synthetic | **54/54 passing** |

## Technical Highlights

- **Walk-forward backtesting**: 10 expanding OOS folds (2021–2026), no look-ahead
- **Pair discovery**: Engle-Granger + Holm correction + OU half-life + Hurst exponent
- **Dynamic hedging**: Kalman filter time-varying β with half-life calibrated z-scores
- **ML filters** (wired, toggle via config): BOCPD change-point, HMM regime, meta-labeling
- **Execution realism**: Zerodha delivery costs (STT asymmetry, GST, stamp duty)
- **Analytics**: Sharpe, Deflated Sharpe, IR, beta, gross/net attribution, fold breakdown

## Commands to Reproduce

```bash
cd Pairs-Trading-engine
pip install -e .
make data && make backtest && make report
open reports/tearsheets/banking_statarb_tearsheet.html
```

## Resume Bullet Points (copy-paste ready)

- Developed end-to-end NSE financial sector statistical arbitrage engine covering 22 stocks and 231 pair combinations with walk-forward OOS validation across 10 folds (2021–2026)
- Implemented Kalman dynamic hedge ratios, OU half-life calibrated z-score signals, and Holm-Bonferroni corrected cointegration screening to reduce false pair discovery
- Integrated ML layer: Bayesian change-point detection (BOCPD), 3-state HMM regime filter, and triple-barrier meta-labeling for entry gating
- Built share-based backtest with Indian market frictions (STT, GST, stamp duty) and vol-target position sizing; achieved market-neutral beta (-0.002) vs Bank Nifty
- Delivered publication-quality Plotly HTML tearsheet with PRD criteria tracking, before/after comparison, per-fold Sharpe breakdown, and gross/net P&L attribution

## Honest Assessment

Real NSE financial pair spreads remain challenging post-cost (sector beta crowding, relationship instability). The engine is research-grade and resume-ready; live alpha requires further tuning via `scripts/06_parameter_sweep.py` or enabling BOCPD/HMM filters with longer runtime.
