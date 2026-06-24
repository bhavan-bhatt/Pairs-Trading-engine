"""Tests for cointegration module."""

import numpy as np
import pandas as pd

from pairs_trading.stats.cointegration import (
    engle_granger_test,
    rolling_cointegration_stability,
    screen_all_pairs,
)


def test_engle_granger_finds_cointegrated_pair(cointegrated_pair):
    y, x = cointegrated_pair
    pval, hedge, intercept = engle_granger_test(y, x)
    assert pval < 0.01
    assert 0.5 < hedge < 1.1


def test_screen_all_pairs_finds_synthetic(cointegrated_pair):
    y, x = cointegrated_pair
    panel = np.exp(pd.concat([y, x], axis=1))  # noqa: F821
    panel.columns = ["STOCK_A", "STOCK_B"]
    results = screen_all_pairs(
        panel,
        min_half_life=1.0,
        max_half_life=200.0,
        p_threshold=0.05,
        multiple_testing="none",
    )
    assert len(results) == 1
    assert results.iloc[0]["eg_pvalue"] < 0.01


def test_rolling_cointegration_stability(cointegrated_pair):
    y, x = cointegrated_pair
    rolling = rolling_cointegration_stability(y, x, window=100)
    assert len(rolling) == len(y) - 100 + 1
    assert rolling["pvalue"].notna().all()
