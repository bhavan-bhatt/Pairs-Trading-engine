"""Tests for z-score signals."""

import numpy as np
import pandas as pd

from pairs_trading.signals.zscore import (
    generate_signals,
    halflife_calibrated_zscore,
    rolling_zscore,
)
from pairs_trading.stats.ou_process import OUParams


def test_rolling_zscore_no_lookahead(ou_spread):
    lookback = 20
    z = rolling_zscore(ou_spread, lookback=lookback, min_periods=lookback)
    assert z.iloc[:lookback].isna().all()
    assert z.iloc[lookback:].notna().any()


def test_halflife_calibrated_zscore(ou_spread, ou_params):
    z = halflife_calibrated_zscore(ou_spread, ou_params, scale=4.0)
    assert z.notna().sum() > 0


def test_generate_signals_positions():
    z = pd.Series([0, 0, -2.5, -2.0, -0.3, 0, 2.5, 2.0, 0.3, 0])
    signals = generate_signals(z, entry_threshold=2.0, exit_threshold=0.5)
    assert signals.loc[2, "entry_signal"]
    assert signals.loc[2, "position"] == 1
    assert signals.loc[6, "position"] == -1


def test_no_signal_uses_future_info(ou_spread):
    """Verify z-score at t does not include spread at t in rolling stats."""
    lookback = 30
    z = rolling_zscore(ou_spread, lookback=lookback)
    t = lookback + 10
    window = ou_spread.iloc[t - lookback : t]
    manual_mean = window.mean()
    manual_std = window.std()
    manual_z = (ou_spread.iloc[t] - manual_mean) / manual_std
    assert abs(z.iloc[t] - manual_z) < 1e-10
