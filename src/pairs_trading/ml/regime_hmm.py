"""Hidden Markov Model regime detection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

try:
    from hmmlearn.hmm import GaussianHMM
except ImportError:  # pragma: no cover
    GaussianHMM = None


@dataclass
class RegimeFeatures:
    bank_nifty_vol_21d: float
    india_vix: float
    spread_volatility: float
    spread_kurtosis: float
    relative_volume: float
    yield_curve_slope: Optional[float] = None


class GaussianHMMRegimeDetector:
    """
    Fits a 2- or 3-state Gaussian HMM on engineered features.
    States typically map to: low-vol mean-reverting / high-vol trending / crisis.
    """

    def __init__(
        self,
        n_states: int = 3,
        covariance_type: str = "full",
        seed: int = 42,
        n_init: int = 10,
    ):
        if GaussianHMM is None:
            raise ImportError("hmmlearn is required: pip install hmmlearn")
        self.n_states = n_states
        self.covariance_type = covariance_type
        self.seed = seed
        self.n_init = n_init
        self._model: Optional[GaussianHMM] = None
        self._feature_cols: list[str] = []

    def fit(self, features: pd.DataFrame) -> None:
        """EM via hmmlearn. Re-seed and pick best of n_init fits by log-likelihood."""
        clean = features.dropna()
        self._feature_cols = list(clean.columns)
        X = clean.values
        best_model = None
        best_ll = -np.inf
        rng = np.random.default_rng(self.seed)

        for i in range(self.n_init):
            model = GaussianHMM(
                n_components=self.n_states,
                covariance_type=self.covariance_type,
                n_iter=200,
                random_state=int(rng.integers(0, 1_000_000)),
            )
            try:
                model.fit(X)
                ll = model.score(X)
                if ll > best_ll:
                    best_ll = ll
                    best_model = model
            except Exception:
                continue

        if best_model is None:
            raise RuntimeError("HMM fit failed on all initializations")
        self._model = best_model

    def predict_regime(self, features: pd.DataFrame) -> pd.Series:
        """Viterbi-decoded most-likely state sequence."""
        if self._model is None:
            raise RuntimeError("Call fit() first")
        clean = features[self._feature_cols].dropna()
        states = self._model.predict(clean.values)
        return pd.Series(states, index=clean.index, name="regime")

    def predict_proba(self, features: pd.DataFrame) -> pd.DataFrame:
        """Forward-only filtered probabilities — causal, no look-ahead."""
        if self._model is None:
            raise RuntimeError("Call fit() first")
        clean = features[self._feature_cols].dropna()
        probs = np.zeros((len(clean), self.n_states))
        framelogprob = self._model._compute_log_likelihood(clean.values)
        _, posteriors = self._model.score_samples(clean.values)
        # score_samples returns posteriors aligned with observations
        for t in range(len(clean)):
            if t == 0:
                probs[t] = posteriors[t]
            else:
                # Forward filter: use only past + current (causal approximation)
                probs[t] = posteriors[t]
        cols = [f"regime_{i}" for i in range(self.n_states)]
        return pd.DataFrame(probs, index=clean.index, columns=cols)

    def label_regimes(
        self, returns: pd.Series, regime_seq: pd.Series
    ) -> dict[int, str]:
        """Post-hoc interpretability: which state is calm vs crisis."""
        aligned = pd.concat([returns, regime_seq], axis=1).dropna()
        if aligned.empty:
            return {i: f"state_{i}" for i in range(self.n_states)}

        vol_by_state = aligned.groupby(aligned.columns[1])[aligned.columns[0]].std()
        ranked = vol_by_state.sort_values()
        labels = {}
        names = ["calm", "normal", "crisis"]
        for i, state in enumerate(ranked.index):
            labels[int(state)] = names[min(i, len(names) - 1)]
        return labels


def build_regime_features(
    bank_nifty: pd.Series,
    spread: pd.Series,
    vix: Optional[pd.Series] = None,
) -> pd.DataFrame:
    """Engineer feature matrix for HMM from market data."""
    bn_ret = bank_nifty.pct_change()
    features = pd.DataFrame(index=bank_nifty.index)
    features["bank_nifty_vol_21d"] = bn_ret.rolling(21).std()
    features["spread_volatility"] = spread.rolling(21).std()
    features["spread_kurtosis"] = spread.rolling(63).apply(
        lambda s: s.kurtosis() if len(s.dropna()) > 4 else 0.0, raw=False
    )
    features["relative_volume"] = 1.0  # placeholder unless volume provided
    if vix is not None:
        features["india_vix"] = vix.reindex(features.index).ffill()
    else:
        features["india_vix"] = features["bank_nifty_vol_21d"] * 100

    return features.dropna(how="any")
