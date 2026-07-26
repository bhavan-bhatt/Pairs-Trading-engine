"""Tests for portfolio sizing."""

import numpy as np
import pandas as pd

from pairs_trading.portfolio.sizing import (
    compute_pair_notional,
    fixed_notional_sizing,
    kelly_fractional_sizing,
    shares_from_notional,
    spread_diff_vol,
    vol_target_sizing,
)


def test_fixed_notional():
    assert fixed_notional_sizing(1_000_000, 4, leverage=1.0) == 250_000


def test_spread_diff_vol_stable():
    rng = np.random.default_rng(0)
    spread = pd.Series(np.cumsum(rng.standard_normal(300) * 0.01))
    vol = spread_diff_vol(spread)
    assert vol > 0
    assert vol < 1.0


def test_vol_target_respects_floor():
    capital = 1_000_000
    rng = np.random.default_rng(1)
    spread = pd.Series(np.cumsum(rng.standard_normal(300) * 0.001))
    notional = compute_pair_notional(
        capital, 3, spread, spread.index[-1], method="vol_target", min_notional_frac=0.10
    )
    assert notional >= capital * 0.10 / 3 * 0.9


def test_kelly_fractional():
    f = kelly_fractional_sizing(expected_edge=0.01, variance=0.0004, kelly_fraction=0.25)
    assert 0 < f <= 3.0


def test_shares_from_notional_lot():
    assert shares_from_notional(50_000, 100.0, lot_size=1) == 500
