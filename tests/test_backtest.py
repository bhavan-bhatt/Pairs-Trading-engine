"""Tests for backtest engine."""

import numpy as np
import pandas as pd

from pairs_trading.backtest.engine import BacktestConfig, run_backtest
from pairs_trading.signals.zscore import generate_signals, rolling_zscore


def _synthetic_pair_backtest(use_lookahead: bool = False):
    n = 300
    rng = np.random.default_rng(42)
    idx = pd.bdate_range("2020-01-01", periods=n)
    x = np.cumsum(rng.standard_normal(n) * 0.005) + 4.0
    spread = rng.standard_normal(n) * 0.02
    y = 0.9 * x + spread
    prices = pd.DataFrame(
        {"STOCK_A": np.exp(y), "STOCK_B": np.exp(x)}, index=idx
    )
    log_spread = pd.Series(y - 0.9 * x, index=idx)
    z = rolling_zscore(log_spread, lookback=30, min_periods=30)
    signals = generate_signals(z, entry_threshold=1.5, exit_threshold=0.3)
    beta = pd.Series(0.9, index=idx)
    pair = ("STOCK_A", "STOCK_B")
    config = BacktestConfig(
        initial_capital=1_000_000,
        use_lookahead=use_lookahead,
        max_active_pairs=1,
    )
    return run_backtest(
        {pair: signals},
        {pair: beta},
        prices,
        config,
    )


def test_backtest_produces_positive_costs():
    result = _synthetic_pair_backtest(use_lookahead=False)
    assert result.metadata["total_costs"] >= 0
    assert len(result.equity_curve) == 300


def test_lookahead_inflates_or_matches_sharpe():
    clean = _synthetic_pair_backtest(use_lookahead=False)
    buggy = _synthetic_pair_backtest(use_lookahead=True)
    clean_ret = clean.returns.std()
    buggy_ret = buggy.returns.std()
    # Look-ahead should not reduce return volatility advantage; often higher Sharpe
    clean_sharpe = clean.returns.mean() / clean_ret if clean_ret > 0 else 0
    buggy_sharpe = buggy.returns.mean() / buggy_ret if buggy_ret > 0 else 0
    assert buggy_sharpe >= clean_sharpe - 0.01


def test_equity_curve_no_nan():
    result = _synthetic_pair_backtest()
    assert result.equity_curve.notna().all()
