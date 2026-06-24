"""Tests for analytics metrics."""

import numpy as np
import pandas as pd

from pairs_trading.analytics.metrics import (
    calmar_ratio,
    max_drawdown,
    sharpe_ratio,
    sortino_ratio,
)


def test_sharpe_positive_for_upward_drift():
    idx = pd.bdate_range("2020-01-01", periods=252)
    returns = pd.Series(0.001, index=idx)
    rf = pd.Series(0.0, index=idx)
    assert sharpe_ratio(returns, rf) > 0


def test_max_drawdown():
    equity = pd.Series([100, 110, 90, 95])
    dd, peak, trough = max_drawdown(equity)
    assert dd < 0
    assert peak == equity.index[1]
    assert trough == equity.index[2]


def test_sortino_and_calmar():
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2020-01-01", periods=252)
    returns = pd.Series(rng.normal(0.0005, 0.01, 252), index=idx)
    rf = pd.Series(0.0, index=idx)
    assert sortino_ratio(returns, rf) > -5
    assert calmar_ratio(returns) > -5
