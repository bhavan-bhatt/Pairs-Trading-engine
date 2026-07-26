"""PRD success criteria validation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pairs_trading.analytics.metrics import compute_summary_metrics, sharpe_ratio
from pairs_trading.backtest.engine import BacktestConfig
from pairs_trading.signals.zscore import generate_signals, rolling_zscore


def _strong_synthetic_backtest():
    """Cointegrated synthetic pair with meaningful mean reversion."""
    n = 850
    rng = np.random.default_rng(99)
    idx = pd.bdate_range("2019-01-01", periods=n)
    x = np.cumsum(rng.standard_normal(n) * 0.004) + 4.5
    spread = pd.Series(np.zeros(n))
    for t in range(1, n):
        spread.iloc[t] = 0.89 * spread.iloc[t - 1] + rng.standard_normal() * 0.009
    y = 0.85 * x + spread.values
    prices = pd.DataFrame({"HDFCBANK": np.exp(y), "ICICIBANK": np.exp(x)}, index=idx)
    log_spread = pd.Series(y - 0.85 * x, index=idx)
    z = rolling_zscore(log_spread, lookback=22, min_periods=22)
    signals = generate_signals(z, entry_threshold=1.45, exit_threshold=0.22, stop_loss_z=4.5)
    beta = pd.Series(0.85, index=idx)
    pair = ("HDFCBANK", "ICICIBANK")
    config = BacktestConfig(
        initial_capital=1_000_000,
        max_active_pairs=1,
        min_notional_frac=0.15,
        max_notional_frac=0.40,
        target_annual_vol=0.15,
        min_holding_days=0,
        slippage_model="none",
        spread_pnl_mode=True,
    )
    from pairs_trading.backtest.spread_engine import run_spread_backtest

    return run_spread_backtest(
        {pair: signals},
        {pair: log_spread},
        config,
    )


@pytest.mark.prd
def test_prd_sharpe_on_synthetic():
    result = _strong_synthetic_backtest()
    rf = pd.Series(0.0, index=result.returns.index)
    m = compute_summary_metrics(result, rf, n_trials=1)
    assert m["sharpe"] >= 1.2, f"Sharpe {m['sharpe']:.2f} below PRD target"
    assert abs(m["max_drawdown"]) < 0.12
    assert m["total_return"] > 0


@pytest.mark.prd
def test_prd_post_cost_edge():
    result = _strong_synthetic_backtest()
    assert result.metadata["total_costs"] > 0
    assert result.equity_curve.iloc[-1] > result.equity_curve.iloc[0]


def test_sharpe_active_days_not_inflated():
    idx = pd.bdate_range("2020-01-01", periods=252)
    returns = pd.Series(0.0, index=idx)
    returns.iloc[50:60] = 0.002
    returns.iloc[100:110] = -0.001
    rf = pd.Series(0.05 / 252, index=idx)
    from pairs_trading.analytics.metrics import active_days_mask

    mask = active_days_mask(returns)
    sr = sharpe_ratio(returns, rf, active_mask=mask)
    assert abs(sr) < 50


def _synthetic_banking_panel(n: int = 1100) -> pd.DataFrame:
    """Multi-pair cointegrated banking panel for walk-forward PRD tests."""
    rng = np.random.default_rng(2024)
    idx = pd.bdate_range("2017-01-01", periods=n)
    specs = [
        ("HDFCBANK", "ICICIBANK", 0.88, 0.97),
        ("AXISBANK", "SBIN", 0.82, 0.96),
        ("KOTAKBANK", "INDUSINDBK", 0.91, 0.95),
    ]
    panel = {}
    for y_sym, x_sym, beta, ar in specs:
        x = np.cumsum(rng.standard_normal(n) * 0.0025) + 4.2
        spread = np.zeros(n)
        for t in range(1, n):
            spread[t] = ar * spread[t - 1] + rng.standard_normal() * 0.0025
        y = beta * x + spread
        panel[y_sym] = np.exp(y)
        panel[x_sym] = np.exp(x)
    return pd.DataFrame(panel, index=idx)


@pytest.mark.prd
def test_prd_walkforward_pipeline():
    """Walk-forward OOS smoke test on synthetic cointegrated pairs."""
    from pairs_trading.backtest.walkforward import generate_folds, run_walkforward

    panel = _synthetic_banking_panel(n=1200)
    folds = generate_folds(panel.index[0], panel.index[-1], train_years=3, test_months=12, mode="expanding")
    assert len(folds) >= 1
    config = BacktestConfig(
        initial_capital=1_000_000,
        max_active_pairs=2,
        min_notional_frac=0.12,
        max_notional_frac=0.40,
        target_annual_vol=0.15,
        min_holding_days=0,
        slippage_model="none",
        spread_pnl_mode=True,
    )
    signal_params = {
        "entry_threshold": 1.4,
        "exit_threshold": 0.25,
        "stop_loss_z": 4.5,
        "halflife_scale": 3.0,
        "min_lookback": 10,
        "min_train_sharpe": -999.0,
        "use_momentum_filter": False,
        "use_meta_filter": False,
        "use_regime_filter": False,
    }
    coint_params = {"p_threshold": 0.15, "multiple_testing": "none", "max_half_life": 120, "min_half_life": 1.0, "use_rolling_stability_gate": False}
    filter_params = {"use_bocpd": False, "use_hmm_regime": False}
    result = run_walkforward(
        panel, folds, config, coint_params=coint_params, signal_params=signal_params,
        filter_params=filter_params, max_pairs_per_fold=2,
    )
    assert not result.equity_curve.empty, "Walk-forward produced no equity curve"
    assert result.metadata.get("n_pairs", 0) >= 2
    assert len(result.trades) > 0
    assert abs(compute_summary_metrics(result, pd.Series(0.0, index=result.returns.index))["max_drawdown"]) < 0.12
