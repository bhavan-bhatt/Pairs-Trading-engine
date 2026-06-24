"""Bayesian Online Change-Point Detection (Adams & MacKay 2007)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _student_t_pdf(x: float, mu: float, sigma2: float, nu: float) -> float:
    """Predictive density for Normal-Inverse-Gamma."""
    sigma2 = max(sigma2, 1e-12)
    return float(
        (1 + nu * (x - mu) ** 2 / sigma2) ** (-(nu + 1) / 2) / np.sqrt(2 * np.pi * sigma2)
    )


def bayesian_online_change_point(
    spread: pd.Series,
    hazard_rate: float = 1.0 / 250,
    mu0: float = 0.0,
    kappa0: float = 1.0,
    alpha0: float = 1.0,
    beta0: float = 1.0,
) -> pd.DataFrame:
    """
    Adams & MacKay (2007) BOCPD with Gaussian likelihood and NIG conjugate prior.

    Returns DataFrame with columns [p_change, expected_run_length].
    p_change is the probability mass on r_t = 0 (change-point today).
    """
    clean = spread.dropna().astype(float)
    n = len(clean)
    if n == 0:
        return pd.DataFrame(columns=["p_change", "expected_run_length"])

    # Sufficient statistics per run length
    max_run = n + 1
    log_R = np.full((n + 1, max_run), -np.inf)
    log_R[0, 0] = 0.0

    mu = np.zeros((n + 1, max_run))
    kappa = np.full((n + 1, max_run), kappa0)
    alpha = np.full((n + 1, max_run), alpha0)
    beta = np.full((n + 1, max_run), beta0)

    mu[0, 0] = mu0
    p_change = np.zeros(n)
    expected_run = np.zeros(n)

    for t in range(n):
        x = clean.iloc[t]
        pred_probs = np.zeros(t + 2)

        for r in range(t + 1):
            if log_R[t, r] == -np.inf:
                continue
            mu_t = mu[t, r]
            kappa_t = kappa[t, r]
            alpha_t = alpha[t, r]
            beta_t = beta[t, r]
            nu = 2 * alpha_t
            sigma2 = beta_t * (kappa_t + 1) / (alpha_t * kappa_t)
            pred_probs[r + 1] = log_R[t, r] + np.log(1 - hazard_rate) + np.log(
                max(_student_t_pdf(x, mu_t, sigma2, nu), 1e-300)
            )
            pred_probs[0] = np.logaddexp(
                pred_probs[0],
                log_R[t, r] + np.log(hazard_rate) + np.log(max(_student_t_pdf(x, mu0, beta0 / alpha0, 2 * alpha0), 1e-300)),
            )

        log_R[t + 1, : t + 2] = pred_probs[: t + 2] - np.logaddexp.reduce(pred_probs[: t + 2])
        R = np.exp(log_R[t + 1, : t + 2])
        R /= R.sum() + 1e-300

        p_change[t] = R[0]
        expected_run[t] = np.sum(np.arange(len(R)) * R)

        # Update sufficient statistics
        for r in range(t + 2):
            if r == 0:
                mu[t + 1, 0] = mu0
                kappa[t + 1, 0] = kappa0
                alpha[t + 1, 0] = alpha0
                beta[t + 1, 0] = beta0
            else:
                mu_prev = mu[t, r - 1]
                kappa_prev = kappa[t, r - 1]
                alpha_prev = alpha[t, r - 1]
                beta_prev = beta[t, r - 1]
                kappa[t + 1, r] = kappa_prev + 1
                mu[t + 1, r] = (kappa_prev * mu_prev + x) / kappa[t + 1, r]
                alpha[t + 1, r] = alpha_prev + 0.5
                beta[t + 1, r] = beta_prev + 0.5 * kappa_prev * (x - mu_prev) ** 2 / kappa[t + 1, r]

    return pd.DataFrame(
        {"p_change": p_change, "expected_run_length": expected_run},
        index=clean.index,
    )
