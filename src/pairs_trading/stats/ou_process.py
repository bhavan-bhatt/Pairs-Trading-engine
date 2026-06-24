"""Ornstein-Uhlenbeck process calibration."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from pairs_trading.exceptions import NonMeanRevertingError


@dataclass
class OUParams:
    theta: float  # mean reversion speed
    mu: float  # long-run mean
    sigma: float  # volatility
    half_life: float  # ln(2) / theta


def half_life_from_ou(theta: float) -> float:
    """τ_1/2 = ln(2) / theta"""
    if theta <= 0:
        return np.inf
    return float(np.log(2) / theta)


def calibrate_ou_ols(series: pd.Series) -> OUParams:
    """
    Faster but less robust OLS calibration. Use for screening, not trading.
    """
    clean = series.dropna().astype(float)
    x_lag = clean.shift(1).iloc[1:]
    dx = clean.diff().iloc[1:]
    aligned = pd.concat([dx, x_lag], axis=1).dropna()
    if len(aligned) < 5:
        raise NonMeanRevertingError("Insufficient data for OU calibration")

    dx_vals = aligned.iloc[:, 0].values
    x_vals = aligned.iloc[:, 1].values
    n = len(x_vals)
    x_mean = x_vals.mean()

    b_num = np.sum((x_vals - x_mean) * (dx_vals - dx_vals.mean()))
    b_den = np.sum((x_vals - x_mean) ** 2)
    b = b_num / b_den if b_den != 0 else 0.0
    a = dx_vals.mean() - b * x_mean

    if b >= 0:
        raise NonMeanRevertingError(f"No mean reversion: AR(1) slope b={b:.4f} >= 0")

    theta = -np.log(1 + b)
    mu = -a / b if b != 0 else x_vals.mean()
    residuals = dx_vals - (a + b * x_vals)
    sigma = float(np.std(residuals, ddof=1))

    return OUParams(
        theta=float(theta),
        mu=float(mu),
        sigma=sigma,
        half_life=half_life_from_ou(theta),
    )


def calibrate_ou_mle(series: pd.Series, dt: float = 1.0) -> OUParams:
    """
    Maximum-likelihood calibration of dX_t = theta*(mu - X_t)*dt + sigma*dW_t
    on the discretised AR(1) form: X_t - X_{t-1} = a + b*X_{t-1} + ε_t
    Then: theta = -log(1+b)/dt, mu = -a/b, sigma derived from residual variance.

    Guard against b ≥ 0 (no mean reversion) by raising NonMeanRevertingError.
    """
    clean = series.dropna().astype(float).values
    if len(clean) < 10:
        raise NonMeanRevertingError("Insufficient data for MLE calibration")

    x = clean[:-1]
    y = clean[1:]

    def neg_log_likelihood(params: np.ndarray) -> float:
        theta, mu, log_sigma = params
        sigma = np.exp(log_sigma)
        if theta <= 0 or sigma <= 0:
            return 1e12
        phi = np.exp(-theta * dt)
        cond_mean = mu + (x - mu) * phi
        cond_var = (sigma**2) * (1 - np.exp(-2 * theta * dt)) / (2 * theta)
        if cond_var <= 0:
            return 1e12
        return float(
            0.5 * np.sum(np.log(2 * np.pi * cond_var) + (y - cond_mean) ** 2 / cond_var)
        )

    ols = calibrate_ou_ols(series)
    x0 = np.array([ols.theta, ols.mu, np.log(max(ols.sigma, 1e-6))])
    result = minimize(neg_log_likelihood, x0, method="L-BFGS-B")

    theta, mu, log_sigma = result.x
    sigma = float(np.exp(log_sigma))
    if theta <= 0:
        raise NonMeanRevertingError("MLE found non mean-reverting process")

    return OUParams(
        theta=float(theta),
        mu=float(mu),
        sigma=sigma,
        half_life=half_life_from_ou(theta),
    )


def simulate_ou(
    params: OUParams, n_steps: int, x0: float, seed: int, dt: float = 1.0
) -> np.ndarray:
    """
    Exact discretisation of OU (not Euler — too crude for calibration tests):
    X_{t+1} = mu + (X_t - mu)*exp(-theta*dt) + sigma*sqrt((1-exp(-2*theta*dt))/(2*theta)) * Z
    Used in tests to verify our calibrator recovers known parameters.
    """
    rng = np.random.default_rng(seed)
    path = np.zeros(n_steps)
    path[0] = x0
    phi = np.exp(-params.theta * dt)
    noise_scale = params.sigma * np.sqrt(
        (1 - np.exp(-2 * params.theta * dt)) / (2 * params.theta)
    )

    for t in range(1, n_steps):
        z = rng.standard_normal()
        path[t] = params.mu + (path[t - 1] - params.mu) * phi + noise_scale * z

    return path
