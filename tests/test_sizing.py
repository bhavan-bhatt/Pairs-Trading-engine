"""Tests for portfolio sizing."""

import numpy as np
import pandas as pd

from pairs_trading.portfolio.sizing import (
    fixed_notional_sizing,
    kelly_fractional_sizing,
    shares_from_notional,
    vol_target_sizing,
)


def test_fixed_notional():
    assert fixed_notional_sizing(1_000_000, 4, leverage=1.0) == 250_000


def test_vol_target_caps_leverage():
    rng = np.random.default_rng(0)
    low_vol = pd.Series(rng.standard_normal(252) * 0.001)
    scale = vol_target_sizing(low_vol, target_annual_vol=0.10)
    assert scale <= 3.0


def test_kelly_fractional():
    f = kelly_fractional_sizing(expected_edge=0.01, variance=0.0004, kelly_fraction=0.25)
    assert 0 < f <= 3.0


def test_shares_from_notional_lot():
    assert shares_from_notional(50_000, 100.0, lot_size=1) == 500
    assert shares_from_notional(50_000, 100.0, lot_size=10) == 500
