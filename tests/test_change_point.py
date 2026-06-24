"""Tests for BOCPD change-point detection."""

import numpy as np
import pandas as pd

from pairs_trading.ml.change_point import bayesian_online_change_point


def test_bocpd_detects_known_break():
    rng = np.random.default_rng(0)
    n = 200
    part1 = rng.normal(0, 0.5, 100)
    part2 = rng.normal(2.0, 0.5, 100)
    series = pd.Series(np.concatenate([part1, part2]))
    result = bayesian_online_change_point(series, hazard_rate=1 / 50)
    # Spike in p_change within 5 bars of break at index 100
    window = result["p_change"].iloc[100:106]
    assert window.max() > 0.05
