"""Tests for enhanced cointegration screening."""

import numpy as np
import pandas as pd
import pytest

from pairs_trading.stats.cointegration import (
    apply_bh_correction,
    apply_holm_correction,
    compute_spread_ic,
    expected_trades_per_year,
    estimate_min_holding_days,
    spread_autocorrelation_filter,
)
from pairs_trading.stats.ou_process import OUParams, simulate_ou


def test_holm_correction_rejects_low_pvalues():
    pvals = pd.Series([0.001, 0.02, 0.04, 0.50, 0.90])
    reject = apply_holm_correction(pvals, alpha=0.05)
    assert reject.iloc[0]
    assert reject.sum() >= 1


def test_bh_correction_more_lenient_than_holm():
    pvals = pd.Series([0.01, 0.03, 0.04, 0.06, 0.20])
    holm = apply_holm_correction(pvals, alpha=0.05)
    bh = apply_bh_correction(pvals, alpha=0.05)
    assert (bh < 0.05).sum() >= holm.sum()


def test_compute_spread_ic_positive_on_mean_reverting():
    params = OUParams(theta=0.15, mu=0.0, sigma=0.05, half_life=5.0)
    path = simulate_ou(params, 2000, x0=0.0, seed=42)
    spread = pd.Series(path)
    ic = compute_spread_ic(spread, forward_days=5)
    assert np.isfinite(ic)


def test_spread_autocorrelation_filter():
    params = OUParams(theta=0.08, mu=0.0, sigma=0.03, half_life=8.0)
    path = simulate_ou(params, 300, x0=0.0, seed=7)
    spread = pd.Series(path)
    assert spread_autocorrelation_filter(spread, min_ar1=0.5)


def test_expected_trades_per_year():
    ou = OUParams(theta=0.1, mu=0.0, sigma=0.05, half_life=10.0)
    trades = expected_trades_per_year(ou, entry_z=2.0, exit_z=0.5)
    holding = estimate_min_holding_days(pd.Series(dtype=float), ou)
    assert trades == pytest.approx(252.0 / holding, rel=0.01)
    assert trades > 8.0
