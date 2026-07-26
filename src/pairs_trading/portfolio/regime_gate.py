"""Regime gate: unified HMM + BOCPD entry filter for the backtest pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import numpy as np
import pandas as pd
from scipy.special import logsumexp

if TYPE_CHECKING:
    from pairs_trading.ml.regime_hmm import GaussianHMMRegimeDetector


@dataclass
class RegimeGateConfig:
    min_prob_to_enter: float = 0.60
    bocpd_blackout_days: int = 10
    bocpd_change_threshold: float = 0.50
    mean_reverting_state: int = 0


class RegimeGate:
    """
    Stateful filter gating entries on:
      1. HMM forward-filtered P(mean-reverting state)
      2. BOCPD structural-break blackouts

    Pure-functional output: returns allow/deny with reason string.
    """

    def __init__(
        self,
        hmm_model: GaussianHMMRegimeDetector,
        bocpd_probs: pd.Series,
        config: RegimeGateConfig,
    ):
        self.hmm = hmm_model
        self.bocpd_probs = bocpd_probs.sort_index()
        self.config = config
        self._blackout_until: Optional[pd.Timestamp] = None

    def update_blackout(self, as_of: pd.Timestamp) -> None:
        """Pause new entries for bocpd_blackout_days after a break signal."""
        as_of = pd.Timestamp(as_of).normalize()
        self._blackout_until = as_of + pd.Timedelta(days=self.config.bocpd_blackout_days)

    def is_entry_allowed(
        self,
        as_of: pd.Timestamp,
        features: pd.Series,
    ) -> tuple[bool, str]:
        """
        Query whether a new entry is allowed at `as_of`.

        Uses HMM forward-only filtered probabilities (no Viterbi smoothing).
        """
        as_of = pd.Timestamp(as_of).normalize()

        if self._blackout_until is not None and as_of <= self._blackout_until:
            return False, "bocpd_blackout"

        if as_of in self.bocpd_probs.index:
            p_change = float(self.bocpd_probs.loc[as_of])
        else:
            p_change = float(self.bocpd_probs.asof(as_of)) if len(self.bocpd_probs) else 0.0

        if np.isfinite(p_change) and p_change > self.config.bocpd_change_threshold:
            self.update_blackout(as_of)
            return False, "new_break"

        feat_row = _feature_row_at(as_of, features)
        if feat_row.empty:
            return True, "allowed"

        probs = _forward_filter_probs(self.hmm, feat_row)
        if probs.empty:
            return True, "allowed"

        mr_state = self.config.mean_reverting_state
        p_mr = float(probs.iloc[0, mr_state]) if mr_state < probs.shape[1] else 0.0
        if p_mr < self.config.min_prob_to_enter:
            return False, "wrong_regime"

        return True, "allowed"

    def entry_allow_series(
        self,
        features: pd.DataFrame,
    ) -> tuple[pd.Series, pd.Series]:
        """Vectorized entry mask + reason codes for a date index."""
        allow = pd.Series(True, index=features.index)
        reasons = pd.Series("allowed", index=features.index, dtype=object)
        self._blackout_until = None

        for dt in features.index:
            row = features.loc[dt]
            ok, reason = self.is_entry_allowed(dt, row)
            allow.loc[dt] = ok
            reasons.loc[dt] = reason

        return allow, reasons

    def get_regime_series(
        self,
        start: pd.Timestamp,
        end: pd.Timestamp,
        features: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Regime diagnostics for tearsheet overlay.

        Columns: date, hmm_state, p_mean_reverting, p_trending, p_crisis,
                 bocpd_p_change, in_blackout, entry_allowed
        """
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        feat = features.loc[start:end].dropna(how="any")
        if feat.empty:
            return pd.DataFrame()

        probs = _forward_filter_probs(self.hmm, feat)
        allow, reasons = self.entry_allow_series(feat)

        hmm_state = probs.values.argmax(axis=1)
        mr = self.config.mean_reverting_state
        p_mr = probs.iloc[:, mr] if mr < probs.shape[1] else pd.Series(0.0, index=feat.index)

        bocpd = self.bocpd_probs.reindex(feat.index).ffill()
        in_blackout = ~allow & reasons.eq("bocpd_blackout")

        out = pd.DataFrame(
            {
                "date": feat.index,
                "hmm_state": hmm_state,
                "p_mean_reverting": p_mr.values,
                "p_trending": probs.iloc[:, min(1, probs.shape[1] - 1)].values,
                "p_crisis": probs.iloc[:, min(2, probs.shape[1] - 1)].values
                if probs.shape[1] > 2
                else np.zeros(len(feat)),
                "bocpd_p_change": bocpd.values,
                "in_blackout": in_blackout.values,
                "entry_allowed": allow.values,
                "filter_reason": reasons.values,
            }
        )
        return out.set_index("date")


def _feature_row_at(as_of: pd.Timestamp, features: pd.Series | pd.DataFrame) -> pd.DataFrame:
    """Normalize a feature vector or panel row for HMM scoring at `as_of`."""
    as_of = pd.Timestamp(as_of)
    if isinstance(features, pd.DataFrame):
        return features.reindex([as_of]).dropna(how="any")
    if isinstance(features, pd.Series):
        if isinstance(features.index, pd.DatetimeIndex) or features.name == "date":
            return features.to_frame().T.reindex([as_of]).dropna(how="any")
        # Single-day feature vector (index = feature names)
        return pd.DataFrame([features.values], index=[as_of], columns=features.index)
    return pd.DataFrame()


def _forward_filter_probs(
    hmm: GaussianHMMRegimeDetector,
    features: pd.DataFrame,
) -> pd.DataFrame:
    """Causal forward-filtered state probabilities P(state_t | obs_{1:t})."""
    model = hmm._model
    if model is None:
        raise RuntimeError("HMM not fitted")

    cols = hmm._feature_cols
    X = features[cols].dropna().values
    idx = features[cols].dropna().index
    if len(X) == 0:
        return pd.DataFrame()

    log_start = np.log(model.startprob_ + 1e-300)
    log_trans = np.log(model.transmat_ + 1e-300)
    framelogprob = model._compute_log_likelihood(X)
    n_samples, n_components = framelogprob.shape

    log_alpha = np.zeros((n_samples, n_components))
    log_alpha[0] = log_start + framelogprob[0]
    log_alpha[0] -= logsumexp(log_alpha[0])

    for t in range(1, n_samples):
        prev = log_alpha[t - 1][:, None] + log_trans
        log_alpha[t] = logsumexp(prev, axis=0) + framelogprob[t]
        log_alpha[t] -= logsumexp(log_alpha[t])

    probs = np.exp(log_alpha)
    cols_out = [f"regime_{i}" for i in range(n_components)]
    return pd.DataFrame(probs, index=idx, columns=cols_out)


def build_regime_features(
    bank_nifty: pd.Series,
    spread: pd.Series,
    india_vix: Optional[pd.Series] = None,
    spread_zscore: Optional[pd.Series] = None,
    lookback: int = 21,
    standardize_window: int = 252,
) -> pd.DataFrame:
    """
    Feature matrix for HMM — all features use only data up to time t.

    Vol features are log-transformed; rolling z-score standardization avoids
    full-sample look-ahead.
    """
    bn = bank_nifty.sort_index().astype(float)
    sp = spread.reindex(bn.index).ffill()
    bn_ret = np.log(bn).diff()

    features = pd.DataFrame(index=bn.index)
    features["bank_nifty_vol_21d"] = bn_ret.rolling(lookback).std()
    features["bank_nifty_return_5d"] = bn_ret.rolling(5).sum()
    features["spread_vol_21d"] = sp.diff().rolling(lookback).std()

    if spread_zscore is not None:
        features["spread_zscore"] = spread_zscore.reindex(bn.index).ffill()
    else:
        sp_mu = sp.rolling(standardize_window, min_periods=lookback).mean()
        sp_sd = sp.rolling(standardize_window, min_periods=lookback).std()
        features["spread_zscore"] = (sp - sp_mu) / sp_sd.replace(0, np.nan)

    if india_vix is not None:
        features["india_vix_level"] = np.log(india_vix.reindex(bn.index).ffill().clip(lower=1e-6))
    else:
        features["india_vix_level"] = np.log(
            (features["bank_nifty_vol_21d"] * np.sqrt(252) * 100).clip(lower=1e-6)
        )

    # Log-transform vol features for Gaussian emissions
    for col in ["bank_nifty_vol_21d", "spread_vol_21d"]:
        features[col] = np.log(features[col].clip(lower=1e-8))

    # Rolling standardization (causal)
    for col in features.columns:
        mu = features[col].rolling(standardize_window, min_periods=lookback).mean()
        sd = features[col].rolling(standardize_window, min_periods=lookback).std()
        features[col] = (features[col] - mu) / sd.replace(0, np.nan)

    return features.dropna(how="any")


def identify_mean_reverting_state(
    hmm: GaussianHMMRegimeDetector,
    features: pd.DataFrame,
) -> int:
    """Pick HMM state with lowest average Bank Nifty vol (calm / mean-reverting)."""
    if hmm._model is None or features.empty:
        return 0

    probs = _forward_filter_probs(hmm, features)
    states = probs.values.argmax(axis=1)
    vol_col = "bank_nifty_vol_21d"
    if vol_col not in features.columns:
        return 0

    aligned = features.loc[probs.index]
    vol_by_state = {}
    for state in range(hmm.n_states):
        mask = states == state
        if mask.any():
            vol_by_state[state] = float(aligned.loc[mask, vol_col].mean())
    if not vol_by_state:
        return 0
    return int(min(vol_by_state, key=vol_by_state.get))
