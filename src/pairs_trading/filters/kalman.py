"""Kalman filter for dynamic hedge ratio estimation."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from scipy.optimize import minimize


@dataclass
class KalmanState:
    beta: np.ndarray  # state mean, shape (T, 2): [β_t, α_t]
    P: np.ndarray  # state covariance, shape (T, 2, 2)
    innovations: np.ndarray  # one-step prediction errors
    innovation_var: np.ndarray  # variance of innovations
    log_likelihood: float
    reset_dates: list[pd.Timestamp] = field(default_factory=list)


class KalmanHedgeRatio:
    """
    State-space model for dynamic hedge ratio:

      State equation:    [β_t]   = [β_{t-1}]  + w_t,  w_t ~ N(0, Q)
                         [α_t]     [α_{t-1}]

      Observation eq.:   y_t = [x_t, 1] @ [β_t, α_t]ᵀ + v_t,   v_t ~ N(0, R)

    where y_t = log(price_A), x_t = log(price_B).

    Q is the state-noise covariance — controls how fast β can drift.
    R is the observation noise — captures spread volatility.

    Parameters can be (a) fixed by the user, (b) estimated by EM, or
    (c) tuned by maximizing marginal likelihood via L-BFGS.
    """

    def __init__(
        self,
        delta: float = 1e-4,
        R: float = 1e-3,
        beta_0: Optional[np.ndarray] = None,
        P_0: Optional[np.ndarray] = None,
    ):
        self.delta = delta
        self.R = R
        self.beta_0 = beta_0 if beta_0 is not None else np.zeros(2)
        self.P_0 = P_0 if P_0 is not None else np.eye(2)
        self._Q = (delta / (1 - delta)) * np.eye(2)

    def _run_filter(
        self,
        y: np.ndarray,
        x: np.ndarray,
        Q: np.ndarray,
        R: float,
        reset_mask: Optional[np.ndarray] = None,
        q_multiplier: Optional[np.ndarray] = None,
    ) -> KalmanState:
        n = len(y)
        beta = np.zeros((n, 2))
        P_hist = np.zeros((n, 2, 2))
        innovations = np.zeros(n)
        innovation_var = np.zeros(n)
        log_likelihood = 0.0
        reset_dates: list[pd.Timestamp] = []

        state = self.beta_0.copy()
        P = self.P_0.copy()
        reset_mask = reset_mask if reset_mask is not None else np.zeros(n, dtype=bool)
        q_multiplier = q_multiplier if q_multiplier is not None else np.ones(n)

        for t in range(n):
            if reset_mask[t]:
                state = self.beta_0.copy()
                P = self.P_0.copy()

            Q_t = Q * float(q_multiplier[t])

            # Predict
            state_pred = state
            P_pred = P + Q_t

            H = np.array([x[t], 1.0])
            y_pred = H @ state_pred
            e = y[t] - y_pred
            S = H @ P_pred @ H.T + R

            innovations[t] = e
            innovation_var[t] = S
            log_likelihood += -0.5 * (np.log(2 * np.pi * S) + e**2 / S)

            # Update
            K = P_pred @ H.T / S
            state = state_pred + K * e
            P = P_pred - np.outer(K, H) @ P_pred

            beta[t] = state
            P_hist[t] = P

        return KalmanState(
            beta=beta,
            P=P_hist,
            innovations=innovations,
            innovation_var=innovation_var,
            log_likelihood=float(log_likelihood),
            reset_dates=reset_dates,
        )

    def fit(self, y: pd.Series, x: pd.Series) -> KalmanState:
        """
        Run the standard Kalman recursion forward through the data.

        At each step t:
          Predict:  β̂_{t|t-1} = β̂_{t-1|t-1}
                    P_{t|t-1}  = P_{t-1|t-1} + Q
          Update:   e_t = y_t - [x_t, 1] @ β̂_{t|t-1}        (innovation)
                    S_t = [x_t, 1] @ P_{t|t-1} @ [x_t, 1]ᵀ + R
                    K_t = P_{t|t-1} @ [x_t, 1]ᵀ / S_t      (Kalman gain)
                    β̂_{t|t} = β̂_{t|t-1} + K_t * e_t
                    P_{t|t} = P_{t|t-1} - K_t @ [x_t, 1] @ P_{t|t-1}

        Return KalmanState. The `innovations` series IS your spread.
        """
        aligned = pd.concat([y, x], axis=1).dropna()
        y_arr = aligned.iloc[:, 0].values
        x_arr = aligned.iloc[:, 1].values
        return self._run_filter(y_arr, x_arr, self._Q, self.R)

    def fit_em(self, y: pd.Series, x: pd.Series, n_iter: int = 50) -> KalmanState:
        """
        Estimate Q and R from data via Expectation-Maximization.
        Use this when you don't want to hand-tune `delta`.
        Initialize from `fit()` and iterate.
        """
        aligned = pd.concat([y, x], axis=1).dropna()
        y_arr = aligned.iloc[:, 0].values
        x_arr = aligned.iloc[:, 1].values

        Q = self._Q.copy()
        R = self.R
        state = self.fit(y, x)

        for _ in range(n_iter):
            beta = state.beta
            innovations = state.innovations

            # M-step: update R from innovation variance
            R = max(float(np.var(innovations)), 1e-8)

            # M-step: update Q from state transitions
            diffs = np.diff(beta, axis=0)
            Q = np.cov(diffs.T) if len(diffs) > 2 else self._Q.copy()
            Q = Q + 1e-8 * np.eye(2)

            state = self._run_filter(y_arr, x_arr, Q, R)

        self._Q = Q
        self.R = R
        return state

    def fit_mle(self, y: pd.Series, x: pd.Series) -> KalmanState:
        """
        L-BFGS-B maximization of the log-likelihood over (log Q_diag, log R).
        Often more stable than EM on financial data.
        """
        aligned = pd.concat([y, x], axis=1).dropna()
        y_arr = aligned.iloc[:, 0].values
        x_arr = aligned.iloc[:, 1].values

        def neg_ll(params: np.ndarray) -> float:
            log_q, log_r = params
            q_val = np.exp(log_q)
            r_val = np.exp(log_r)
            Q = q_val * np.eye(2)
            state = self._run_filter(y_arr, x_arr, Q, r_val)
            return -state.log_likelihood

        x0 = np.array([np.log(self.delta / (1 - self.delta)), np.log(self.R)])
        result = minimize(neg_ll, x0, method="L-BFGS-B")

        q_val = np.exp(result.x[0])
        r_val = np.exp(result.x[1])
        self._Q = q_val * np.eye(2)
        self.R = r_val
        return self._run_filter(y_arr, x_arr, self._Q, self.R)


def preprocess_roll_adjusted_input(
    y: pd.Series,
    x: pd.Series,
    y_rolls: pd.Series,
    x_rolls: pd.Series,
    sigma_threshold: float = 3.0,
) -> tuple[pd.Series, pd.Series]:
    """
    Verify Panama-adjusted log-price series have no roll-day outliers.

    On roll dates where |log-return| > sigma_threshold × rolling σ, emit a warning.
    The Kalman filter is sensitive to these jumps — one bad roll causes β to spike.
    """
    aligned = pd.concat([y, x, y_rolls.astype(bool), x_rolls.astype(bool)], axis=1).dropna()
    aligned.columns = ["y", "x", "y_roll", "x_roll"]
    y_out = aligned["y"].copy()
    x_out = aligned["x"].copy()

    for col, roll_col, label in [("y", "y_roll", "y"), ("x", "x_roll", "x")]:
        log_ret = aligned[col].diff()
        roll_sigma = log_ret.rolling(63, min_periods=21).std()
        roll_days = aligned.index[aligned[roll_col].astype(bool)]
        for dt in roll_days:
            if dt not in log_ret.index:
                continue
            ret = float(log_ret.loc[dt])
            sig = float(roll_sigma.loc[dt]) if dt in roll_sigma.index else np.nan
            if np.isfinite(sig) and sig > 0 and abs(ret) > sigma_threshold * sig:
                warnings.warn(
                    f"Roll-day outlier in {label} on {dt.date()}: "
                    f"|return|={abs(ret):.4f} > {sigma_threshold}σ ({sig:.4f}). "
                    "Check Panama adjustment.",
                    stacklevel=2,
                )

    return y_out, x_out


def fit_with_regime_awareness(
    y: pd.Series,
    x: pd.Series,
    bocpd_change_probs: pd.Series,
    reset_threshold: float = 0.50,
    warmup_days: int = 30,
    q_multiplier: float = 5.0,
) -> KalmanState:
    """
    Regime-aware Kalman fit: reset state when BOCPD P(change) exceeds threshold.

    After each reset, apply elevated process noise for `warmup_days` so β adapts
    quickly to structural breaks (e.g. HDFC merger).
    """
    kf = KalmanHedgeRatio()
    aligned = pd.concat([y, x], axis=1).dropna()
    idx = aligned.index
    y_arr = aligned.iloc[:, 0].values
    x_arr = aligned.iloc[:, 1].values
    n = len(y_arr)

    cp = bocpd_change_probs.reindex(idx).ffill().fillna(0.0)
    reset_mask = (cp >= reset_threshold).values

    q_mult = np.ones(n)
    reset_dates: list[pd.Timestamp] = []
    warmup_remaining = 0

    for t in range(n):
        if reset_mask[t]:
            reset_dates.append(pd.Timestamp(idx[t]))
            warmup_remaining = warmup_days
        if warmup_remaining > 0:
            q_mult[t] = q_multiplier
            warmup_remaining -= 1

    state = kf._run_filter(y_arr, x_arr, kf._Q, kf.R, reset_mask=reset_mask, q_multiplier=q_mult)
    state.reset_dates = reset_dates
    return state


def kalman_spread(y: pd.Series, x: pd.Series, state: KalmanState) -> pd.Series:
    """
    Realized spread: s_t = y_t - β_t * x_t - α_t.
    Should be approximately stationary if the model is well-specified.
    """
    aligned = pd.concat([y, x], axis=1).dropna()
    idx = aligned.index
    y_arr = aligned.iloc[:, 0].values
    x_arr = aligned.iloc[:, 1].values
    beta = state.beta[: len(y_arr)]
    spread = y_arr - beta[:, 0] * x_arr - beta[:, 1]
    return pd.Series(spread, index=idx, name="kalman_spread")
