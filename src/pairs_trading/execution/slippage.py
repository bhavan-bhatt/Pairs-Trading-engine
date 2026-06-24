"""Market impact and execution price models."""

from __future__ import annotations


def linear_slippage(trade_size_shares: int, adv_shares: float, k: float = 0.1) -> float:
    """
    Simple linear impact: slippage_bps = k * (size / ADV) * 10000.
    For our universe (large-cap banks), ADV is 5–50M shares → impact is small
    for retail size. Mention this in the article.
    """
    if adv_shares <= 0 or trade_size_shares <= 0:
        return 0.0
    participation = trade_size_shares / adv_shares
    return float(k * participation * 10_000)


def square_root_slippage(
    trade_size_shares: int,
    adv_shares: float,
    daily_vol: float,
    c: float = 0.5,
) -> float:
    """
    Almgren-Chriss-style: slippage_bps = c * σ_daily * sqrt(size/ADV) * 10000.
    Use this when you want to stress-test at institutional size.
    """
    if adv_shares <= 0 or trade_size_shares <= 0 or daily_vol <= 0:
        return 0.0
    participation = trade_size_shares / adv_shares
    return float(c * daily_vol * (participation**0.5) * 10_000)


def apply_execution_price(signal_price: float, side: str, slippage_bps: float) -> float:
    """
    side ∈ {'buy', 'sell'}. Buy fills above signal price, sell below.
    Models adverse selection.
    """
    slip = slippage_bps / 10_000
    side = side.lower()
    if side == "buy":
        return float(signal_price * (1.0 + slip))
    if side == "sell":
        return float(signal_price * (1.0 - slip))
    raise ValueError(f"side must be 'buy' or 'sell', got {side!r}")
