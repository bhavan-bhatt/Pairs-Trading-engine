"""Pair quality gates: rolling cointegration stability, BOCPD, HMM regime."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from pairs_trading.ml.change_point import bayesian_online_change_point
from pairs_trading.ml.regime_hmm import GaussianHMMRegimeDetector, build_regime_features
from pairs_trading.stats.cointegration import engle_granger_test, rolling_cointegration_stability
from pairs_trading.stats.ou_process import calibrate_ou_ols


def rolling_cointegration_pass_rate(
    y: pd.Series,
    x: pd.Series,
    window: int = 252,
    p_threshold: float = 0.05,
) -> float:
    """Fraction of rolling windows where Engle-Granger p-value < threshold."""
    stability = rolling_cointegration_stability(y, x, window=window)
    if stability.empty:
        return 0.0
    passed = (stability["pvalue"] < p_threshold).sum()
    return float(passed / len(stability))


def pair_passes_stability_gate(
    panel: pd.DataFrame,
    pair: tuple[str, str],
    window: int = 252,
    min_pass_rate: float = 0.70,
    p_threshold: float = 0.05,
) -> bool:
    """Require cointegration in >= min_pass_rate of rolling 1Y windows."""
    y_sym, x_sym = pair
    if y_sym not in panel.columns or x_sym not in panel.columns:
        return False
    y = np.log(panel[y_sym].astype(float))
    x = np.log(panel[x_sym].astype(float))
    rate = rolling_cointegration_pass_rate(y, x, window=window, p_threshold=p_threshold)
    return rate >= min_pass_rate


def oos_half_life_ok(spread: pd.Series, max_half_life: float = 45.0, min_half_life: float = 0.0) -> bool:
    """Reject pairs whose OOS spread mean-reverts too slowly (not too fast)."""
    clean = spread.dropna()
    if len(clean) < 30:
        return True
    try:
        ou = calibrate_ou_ols(clean)
    except Exception:
        return True
    if not np.isfinite(ou.half_life) or ou.half_life <= 0:
        return True
    return ou.half_life <= max_half_life


def bocpd_entry_allow(
    spread: pd.Series,
    train_end: pd.Timestamp,
    test_index: pd.DatetimeIndex,
    hazard_rate: float = 1.0 / 250,
    block_threshold: float = 0.75,
) -> pd.Series:
    """
    Block entries when BOCPD change-point probability is elevated.
    Fit hazard on train+test causally (only past data at each step).
    """
    allow = pd.Series(True, index=test_index)
    train_sp = spread.loc[:train_end].dropna()
    if len(train_sp) < 30:
        return allow

    # Run BOCPD on concatenated series; use only causal p_change at each date
    combined = spread.loc[: test_index[-1]].dropna()
    cp = bayesian_online_change_point(combined, hazard_rate=hazard_rate)
    p_change = cp["p_change"].reindex(test_index).ffill()
    allow &= p_change <= block_threshold
    return allow.fillna(True)


def bocpd_force_exit(
    spread: pd.Series,
    as_of: pd.Timestamp,
    hazard_rate: float = 1.0 / 250,
    exit_threshold: float = 0.85,
) -> bool:
    """True when structural break probability exceeds exit threshold."""
    hist = spread.loc[:as_of].dropna()
    if len(hist) < 20:
        return False
    cp = bayesian_online_change_point(hist, hazard_rate=hazard_rate)
    if cp.empty:
        return False
    return float(cp["p_change"].iloc[-1]) >= exit_threshold


def fit_hmm_regime_filter(
    bank_nifty: pd.Series,
    spread: pd.Series,
    train_end: pd.Timestamp,
    n_states: int = 3,
    seed: int = 42,
) -> tuple[GaussianHMMRegimeDetector, dict[int, str]]:
    """Fit HMM on train window; return detector and state labels."""
    bn_train = bank_nifty.loc[:train_end]
    sp_train = spread.loc[:train_end]
    features = build_regime_features(bn_train, sp_train)
    if len(features) < 100:
        raise ValueError("Insufficient data for HMM fit")

    hmm = GaussianHMMRegimeDetector(n_states=n_states, seed=seed, n_init=5)
    hmm.fit(features)
    regime_seq = hmm.predict_regime(features)
    bn_ret = bank_nifty.pct_change().reindex(features.index)
    labels = hmm.label_regimes(bn_ret, regime_seq)
    return hmm, labels


def hmm_entry_allow(
    hmm: GaussianHMMRegimeDetector,
    labels: dict[int, str],
    bank_nifty: pd.Series,
    spread: pd.Series,
    test_index: pd.DatetimeIndex,
    allowed_regimes: Optional[list[str]] = None,
) -> pd.Series:
    """
    Allow entries only in low-vol / calm HMM states.
    Default: block 'crisis' regime only.
    """
    allowed_regimes = allowed_regimes or ["calm", "normal"]
    calm_states = {s for s, name in labels.items() if name in allowed_regimes}
    if not calm_states:
        calm_states = {min(labels.keys())}

    features = build_regime_features(
        bank_nifty.reindex(test_index).ffill(),
        spread.reindex(test_index).ffill(),
    )
    if features.empty:
        return pd.Series(True, index=test_index)

    regime = hmm.predict_regime(features)
    allow = pd.Series(False, index=test_index)
    for idx in regime.index:
        if idx in allow.index and int(regime.loc[idx]) in calm_states:
            allow.loc[idx] = True
    return allow.reindex(test_index).fillna(False)


def beta_to_benchmark(
    strategy_returns: pd.Series,
    benchmark_returns: pd.Series,
) -> float:
    """OLS beta of strategy returns vs benchmark."""
    aligned = pd.concat([strategy_returns, benchmark_returns], axis=1).dropna()
    if len(aligned) < 30:
        return float("nan")
    y = aligned.iloc[:, 0].values
    x = aligned.iloc[:, 1].values
    var_x = np.var(x, ddof=1)
    if var_x == 0:
        return 0.0
    return float(np.cov(y, x, ddof=1)[0, 1] / var_x)
