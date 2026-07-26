"""Tests for attribution analytics."""

import numpy as np
import pandas as pd
import pytest

from pairs_trading.analytics.attribution import (
    cost_bridge_attribution,
    pair_ic_over_time,
    regime_conditional_sharpe,
    structural_break_chronology,
)
from pairs_trading.execution.costs import IndianEquityCosts, IndianFOCosts, compute_fo_vs_cash_comparison
from pairs_trading.ml.change_point import bayesian_online_change_point


def test_cost_bridge_fo_cheaper_than_cash():
    table = compute_fo_vs_cash_comparison(500_000, lot_size=50, n_lots=1)
    fo = table.loc[table["Leg"] == "Total", "F&O (futures)"].iloc[0]
    cash = table.loc[table["Leg"] == "Total", "Cash (delivery)"].iloc[0]
    assert fo < cash

    trades = pd.DataFrame(
        {
            "gross_pnl": [5000, -2000, 3000],
            "net_pnl": [4800, -2200, 2800],
            "costs": [200, 200, 200],
            "notional": [500_000, 500_000, 500_000],
        }
    )
    bridge = cost_bridge_attribution(trades, IndianFOCosts(), IndianEquityCosts.zerodha_delivery())
    cash_cost_row = bridge.loc[bridge["metric"] == "Cash delivery cost", "value_inr"].iloc[0]
    fo_cost_row = bridge.loc[bridge["metric"] == "F&O cost", "value_inr"].iloc[0]
    assert abs(fo_cost_row) < abs(cash_cost_row)


def test_regime_conditional_sharpe_partition():
    idx = pd.bdate_range("2020-01-01", periods=300)
    rng = np.random.default_rng(42)
    returns = pd.Series(rng.normal(0.0003, 0.01, len(idx)), index=idx)
    regime = pd.Series(rng.integers(0, 3, len(idx)), index=idx)
    rf = pd.Series(0.0, index=idx)

    rc = regime_conditional_sharpe(returns, regime, rf)
    assert rc["n_days"].sum() == len(idx)
    assert len(rc) <= 3


def test_structural_break_detection_known_event():
    idx = pd.bdate_range("2020-01-01", periods=400)
    spread = pd.Series(np.zeros(400), index=idx)
    spread.iloc[200:] = 2.0  # mean shift at t=200

    cp = bayesian_online_change_point(spread, hazard_rate=1 / 100)
    post_break = cp["p_change"].iloc[200:205]
    assert post_break.max() > 0.5

    chron = structural_break_chronology(
        cp["p_change"],
        pd.Series(np.linspace(100, 120, len(idx)), index=idx),
        [{"date": "2020-10-01", "name": "Synthetic break"}],
        threshold=0.50,
    )
    assert not chron.empty


def test_pair_ic_over_time_length():
    idx = pd.bdate_range("2020-01-01", periods=400)
    rng = np.random.default_rng(0)
    spread = pd.Series(rng.normal(0, 1, 400).cumsum() * 0.01, index=idx)
    ic = pair_ic_over_time(spread, rolling_window=126)
    assert len(ic) > 0
