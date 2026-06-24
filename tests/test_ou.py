"""Tests for OU process calibration."""

import numpy as np
import pytest

from pairs_trading.exceptions import NonMeanRevertingError
from pairs_trading.stats.ou_process import (
    calibrate_ou_mle,
    calibrate_ou_ols,
    half_life_from_ou,
    simulate_ou,
    OUParams,
)


def test_half_life_formula():
    theta = 0.1
    assert abs(half_life_from_ou(theta) - np.log(2) / theta) < 1e-10


def test_simulate_ou_shape(ou_params):
    path = simulate_ou(ou_params, n_steps=100, x0=0.0, seed=42)
    assert len(path) == 100


def test_calibrate_ou_recovers_params():
    true_params = OUParams(theta=0.08, mu=0.5, sigma=0.03, half_life=np.log(2) / 0.08)
    path = simulate_ou(true_params, n_steps=2000, x0=0.5, seed=42)
    import pandas as pd

    series = pd.Series(path)
    estimated = calibrate_ou_mle(series)
    assert abs(estimated.theta - true_params.theta) / true_params.theta < 0.10
    assert abs(estimated.mu - true_params.mu) < 0.5


def test_calibrate_ou_ols_on_spread(ou_spread):
    params = calibrate_ou_ols(ou_spread)
    assert params.theta > 0
    assert params.half_life > 0


def test_non_mean_reverting_raises():
    import pandas as pd

    trending = pd.Series(np.linspace(0, 10, 100))
    with pytest.raises(NonMeanRevertingError):
        calibrate_ou_ols(trending)
