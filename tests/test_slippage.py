"""Tests for slippage models."""

from pairs_trading.execution.slippage import (
    apply_execution_price,
    linear_slippage,
    square_root_slippage,
)


def test_linear_slippage_small_for_retail():
    bps = linear_slippage(trade_size_shares=100, adv_shares=5_000_000, k=0.1)
    assert bps < 1.0


def test_apply_execution_price_adverse():
    buy = apply_execution_price(100.0, "buy", 10.0)
    sell = apply_execution_price(100.0, "sell", 10.0)
    assert buy > 100.0
    assert sell < 100.0


def test_sqrt_slippage_scales_with_vol():
    low = square_root_slippage(1000, 1e6, daily_vol=0.01)
    high = square_root_slippage(1000, 1e6, daily_vol=0.03)
    assert high > low
