"""Tests for Kalman hedge ratio filter."""

import numpy as np

from pairs_trading.filters.kalman import KalmanHedgeRatio, kalman_spread


def test_kalman_tracks_piecewise_beta(piecewise_beta_series):
    y, x, beta_true = piecewise_beta_series
    kf = KalmanHedgeRatio(delta=1e-5, R=1e-4)
    state = kf.fit_mle(y, x)
    beta_est = state.beta[:, 0]

    # After transition, should converge toward 1.2 within ~60 days
    post_transition = beta_est[560:620]
    assert np.mean(post_transition) > 1.0

    # Early period should be closer to 0.8
    early = beta_est[400:480]
    assert np.mean(early) < 1.0


def test_kalman_spread_stationary(cointegrated_pair):
    y, x = cointegrated_pair
    kf = KalmanHedgeRatio(delta=1e-4)
    state = kf.fit(y, x)
    spread = kalman_spread(y, x, state)
    assert spread.std() < y.std()


def test_kalman_em_converges(cointegrated_pair):
    y, x = cointegrated_pair
    kf = KalmanHedgeRatio()
    state = kf.fit_em(y, x, n_iter=10)
    assert np.isfinite(state.log_likelihood)
    assert len(state.innovations) == len(y.dropna())
