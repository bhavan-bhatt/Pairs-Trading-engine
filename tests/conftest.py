"""Shared pytest fixtures."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pairs_trading.stats.ou_process import OUParams, simulate_ou


@pytest.fixture
def ou_params() -> OUParams:
    return OUParams(theta=0.05, mu=0.0, sigma=0.02, half_life=np.log(2) / 0.05)


@pytest.fixture
def ou_spread(ou_params: OUParams) -> pd.Series:
    path = simulate_ou(ou_params, n_steps=500, x0=0.0, seed=42)
    return pd.Series(path, name="spread")


@pytest.fixture
def cointegrated_pair(ou_params: OUParams) -> tuple[pd.Series, pd.Series]:
    """Synthetic cointegrated pair: y = 0.8*x + spread."""
    n = 500
    rng = np.random.default_rng(123)
    x = np.cumsum(rng.standard_normal(n) * 0.01) + 4.0
    spread = simulate_ou(ou_params, n_steps=n, x0=0.0, seed=99)
    y = 0.8 * x + spread + 0.1
    idx = pd.bdate_range("2020-01-01", periods=n)
    return (
        pd.Series(y, index=idx, name="Y"),
        pd.Series(x, index=idx, name="X"),
    )


@pytest.fixture
def piecewise_beta_series() -> tuple[pd.Series, pd.Series, np.ndarray]:
    """Series with β switching from 0.8 to 1.2 at t=500."""
    n = 1000
    rng = np.random.default_rng(7)
    x = np.cumsum(rng.standard_normal(n) * 0.01) + 4.0
    beta_true = np.where(np.arange(n) < 500, 0.8, 1.2)
    noise = rng.standard_normal(n) * 0.005
    y = beta_true * x + noise
    idx = pd.bdate_range("2018-01-01", periods=n)
    return (
        pd.Series(y, index=idx, name="Y"),
        pd.Series(x, index=idx, name="X"),
        beta_true,
    )
