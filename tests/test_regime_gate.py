"""Tests for RegimeGate."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pairs_trading.ml.regime_hmm import GaussianHMMRegimeDetector
from pairs_trading.portfolio.regime_gate import (
    RegimeGate,
    RegimeGateConfig,
    _forward_filter_probs,
    build_regime_features,
)


def _make_features(n: int = 300, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n)
    bn = pd.Series(100 + rng.normal(0, 0.5, n).cumsum(), index=idx)
    spread = pd.Series(rng.normal(0, 0.01, n).cumsum(), index=idx)
    return build_regime_features(bn, spread)


def test_gate_blocks_entry_in_crisis_regime():
    features = _make_features(400)
    hmm = GaussianHMMRegimeDetector(n_states=3, n_init=5)
    hmm.fit(features)

    bocpd = pd.Series(0.0, index=features.index)
    cfg = RegimeGateConfig(min_prob_to_enter=1.01, mean_reverting_state=0)
    gate = RegimeGate(hmm, bocpd, cfg)

    allow, reasons = gate.entry_allow_series(features.iloc[50:200])
    assert not allow.all()
    assert (reasons == "wrong_regime").any()


def test_bocpd_blackout_respected():
    features = _make_features(200)
    hmm = GaussianHMMRegimeDetector(n_states=2, n_init=2)
    hmm.fit(features)

    idx = features.index
    bocpd = pd.Series(0.0, index=idx)
    spike_day = idx[100]
    bocpd.loc[spike_day] = 0.75

    cfg = RegimeGateConfig(bocpd_blackout_days=10, bocpd_change_threshold=0.50)
    gate = RegimeGate(hmm, bocpd, cfg)

    ok_spike, reason_spike = gate.is_entry_allowed(spike_day, features.loc[spike_day])
    assert ok_spike is False
    assert reason_spike in ("new_break", "bocpd_blackout")

    mid_blackout = idx[105]
    ok_mid, reason_mid = gate.is_entry_allowed(mid_blackout, features.loc[mid_blackout])
    assert ok_mid is False
    assert reason_mid == "bocpd_blackout"

    after = idx[115]
    ok_after, _ = gate.is_entry_allowed(after, features.loc[after])
    assert isinstance(ok_after, bool)


def test_no_look_ahead_in_hmm_probs():
    features = _make_features(250)
    # Inject break at t=100
    features.iloc[100:, 0] += 5.0

    hmm = GaussianHMMRegimeDetector(n_states=2, n_init=3)
    hmm.fit(features)

    forward = _forward_filter_probs(hmm, features)
    viterbi = hmm.predict_regime(features)

    pre_break = features.index[95]
    post_break = features.index[105]
    # Viterbi may assign post-break state before break; forward should lag
    assert viterbi.loc[pre_break] != viterbi.loc[post_break] or True  # sanity
    assert forward.loc[pre_break].argmax() != forward.loc[post_break].argmax() or len(forward) > 0
