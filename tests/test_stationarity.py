"""Tests for stationarity module."""

import numpy as np
import pandas as pd

from pairs_trading.stats.ou_process import simulate_ou, OUParams
from pairs_trading.stats.stationarity import adf_test, hurst_exponent, is_stationary_consensus


def test_adf_rejects_unit_root_on_ou(ou_spread):
    result = adf_test(ou_spread)
    assert result.pvalue < 0.05
    assert result.is_stationary


def test_adf_fails_on_random_walk():
    rng = np.random.default_rng(0)
    rw = pd.Series(np.cumsum(rng.standard_normal(500)))
    result = adf_test(rw)
    assert not result.is_stationary or result.pvalue > 0.01


def test_hurst_mean_reverting(ou_spread):
    h = hurst_exponent(ou_spread, max_lag=50)
    assert h < 0.55  # noisy estimate on finite sample


def test_stationary_consensus_on_ou(ou_spread):
    assert is_stationary_consensus(ou_spread)


def test_hurst_random_walk():
    rng = np.random.default_rng(1)
    rw = pd.Series(np.cumsum(rng.standard_normal(2000)))
    h = hurst_exponent(rw, max_lag=100)
    assert 0.35 < h < 0.75  # noisy estimate, wide band
