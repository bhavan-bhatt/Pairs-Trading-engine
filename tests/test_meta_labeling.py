"""Tests for meta-labeling."""

import numpy as np
import pandas as pd

from pairs_trading.ml.meta_labeling import MetaLabeler, triple_barrier_labels


def test_triple_barrier_labels():
    idx = pd.bdate_range("2020-01-01", periods=50)
    prices = pd.Series(np.linspace(100, 110, 50), index=idx)
    events = idx[[5, 10, 15]]
    labels = triple_barrier_labels(prices, events, pt_sl=(1.0, 1.0), max_holding_days=10)
    assert len(labels) == 3
    assert "label" in labels.columns


def test_meta_labeler_fit_predict():
    rng = np.random.default_rng(0)
    n = 100
    X = pd.DataFrame({"a": rng.standard_normal(n), "b": rng.standard_normal(n)})
    y = pd.Series(rng.integers(0, 2, n))
    ml = MetaLabeler(model_type="random_forest", seed=42)
    ml.fit(X, y)
    probs = ml.predict_proba(X)
    assert len(probs) == n
    assert (probs >= 0).all() and (probs <= 1).all()
