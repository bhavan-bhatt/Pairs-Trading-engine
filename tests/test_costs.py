"""Tests for Indian equity cost model."""

import pytest

from pairs_trading.execution.costs import (
    IndianEquityCosts,
    compute_round_trip_cost,
    cost_in_bps,
    round_trip_cost_bps,
)


def test_zerodha_delivery_round_trip_1_lakh():
    """₹1L delivery round trip should cost roughly 6–8 bps (on turnover)."""
    costs = IndianEquityCosts.zerodha_delivery()
    notional = 100_000.0
    total = compute_round_trip_cost(notional, costs, is_intraday=False)
    bps = round_trip_cost_bps(notional, costs)
    assert 5.0 <= bps <= 10.0, f"Expected 6-8 bps on turnover, got {bps:.2f} bps (₹{total:.0f})"


def test_stt_asymmetric_delivery():
    """Sell-side STT dominates delivery costs."""
    costs = IndianEquityCosts.zerodha_delivery()
    buy_only = costs.stt_buy * 100_000
    sell_stt = costs.stt_sell * 100_000
    assert buy_only == 0.0
    assert sell_stt == 100.0


def test_intraday_lower_stt():
    costs = IndianEquityCosts.zerodha_delivery()
    delivery = compute_round_trip_cost(100_000, costs, is_intraday=False)
    intraday = compute_round_trip_cost(100_000, costs, is_intraday=True)
    assert intraday < delivery


def test_cost_in_bps():
    assert cost_in_bps(100_000, 150) == pytest.approx(15.0)
