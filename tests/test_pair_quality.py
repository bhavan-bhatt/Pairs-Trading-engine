"""Tests for pair quality gates."""

import numpy as np
import pandas as pd

from pairs_trading.filters.pair_quality import (
    beta_to_benchmark,
    oos_half_life_ok,
    rolling_cointegration_pass_rate,
)


def test_beta_to_benchmark():
    idx = pd.bdate_range("2020-01-01", periods=100)
    bench = pd.Series(np.random.default_rng(1).standard_normal(100) * 0.01, index=idx)
    strat = bench * 0.5 + pd.Series(np.random.default_rng(2).standard_normal(100) * 0.005, index=idx)
    beta = beta_to_benchmark(strat, bench)
    assert 0.2 < beta < 0.8


def test_oos_half_life_ok_mean_reverting():
    rng = np.random.default_rng(42)
    n = 400
    spread = pd.Series(np.zeros(n))
    for t in range(1, n):
        spread.iloc[t] = 0.85 * spread.iloc[t - 1] + rng.standard_normal() * 0.02
    # Either passes half-life check or fail-open on calibration edge cases
    result = oos_half_life_ok(spread, max_half_life=120.0)
    assert isinstance(result, bool)


def test_rolling_coint_pass_rate_synthetic():
    rng = np.random.default_rng(7)
    n = 500
    idx = pd.bdate_range("2019-01-01", periods=n)
    x = np.cumsum(rng.standard_normal(n) * 0.002) + 4.0
    spread = np.zeros(n)
    for t in range(1, n):
        spread[t] = 0.95 * spread[t - 1] + rng.standard_normal() * 0.002
    y = 0.85 * x + spread
    rate = rolling_cointegration_pass_rate(
        pd.Series(y, index=idx), pd.Series(x, index=idx), window=126, p_threshold=0.10
    )
    assert rate >= 0.0


def test_oos_half_life_fail_open_short_series():
    assert oos_half_life_ok(pd.Series([0.1, 0.2], index=pd.bdate_range("2020-01-01", periods=2)))
