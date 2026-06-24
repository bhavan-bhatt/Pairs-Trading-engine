"""Indian equity transaction cost model."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class IndianEquityCosts:
    """All as fractions of notional. Defaults for Zerodha-like discount broker."""

    brokerage_pct: float = 0.0003  # 0.03% or ₹20, whichever lower
    brokerage_cap_rupees: float = 20.0
    stt_buy: float = 0.0  # delivery: 0% on buy
    stt_sell: float = 0.001  # delivery: 0.1% on sell
    exchange_txn_charge: float = 0.0000297  # NSE
    sebi_charge: float = 0.0000001  # ₹10 per crore
    gst_on_brokerage_and_exchange: float = 0.18
    stamp_duty_buy: float = 0.00015  # 0.015%, buy side only
    stt_intraday_sell: float = 0.00025  # 0.025% on sell for intraday

    @classmethod
    def zerodha_delivery(cls) -> IndianEquityCosts:
        """Zero-brokerage delivery preset (common for large-cap cash equity)."""
        return cls(brokerage_pct=0.0, brokerage_cap_rupees=0.0)


def _brokerage(notional_inr: float, costs: IndianEquityCosts) -> float:
    if costs.brokerage_pct <= 0:
        return 0.0
    return min(notional_inr * costs.brokerage_pct, costs.brokerage_cap_rupees)


def _leg_cost(
    notional_inr: float,
    costs: IndianEquityCosts,
    side: str,
    is_intraday: bool,
) -> float:
    """Cost for a single buy or sell leg."""
    side = side.lower()
    brokerage = _brokerage(notional_inr, costs)
    exchange = notional_inr * costs.exchange_txn_charge
    sebi = notional_inr * costs.sebi_charge
    gst_base = brokerage + exchange + sebi
    gst = gst_base * costs.gst_on_brokerage_and_exchange

    if side == "buy":
        stt = notional_inr * (costs.stt_intraday_sell if is_intraday else costs.stt_buy)
        stamp = 0.0 if is_intraday else notional_inr * costs.stamp_duty_buy
    else:
        stt_rate = costs.stt_intraday_sell if is_intraday else costs.stt_sell
        stt = notional_inr * stt_rate
        stamp = 0.0

    return brokerage + exchange + sebi + gst + stt + stamp


def compute_round_trip_cost(
    notional_inr: float,
    costs: IndianEquityCosts,
    is_intraday: bool = False,
) -> float:
    """
    Compute total INR cost for a buy-then-sell round trip on a single leg.
    For a pair, you call this for BOTH legs and sum.

    Key insight for the article: STT is asymmetric — only on sell side for delivery.
    This means going long-only has a different cost profile than long-short.
    """
    if notional_inr <= 0:
        return 0.0
    buy_cost = _leg_cost(notional_inr, costs, "buy", is_intraday)
    sell_cost = _leg_cost(notional_inr, costs, "sell", is_intraday)
    return buy_cost + sell_cost


def cost_in_bps(notional: float, cost_inr: float) -> float:
    """Convenience: convert INR cost to bps of single-leg notional."""
    if notional <= 0:
        return 0.0
    return float(cost_inr / notional * 10_000)


def round_trip_cost_bps(
    notional_inr: float,
    costs: IndianEquityCosts,
    is_intraday: bool = False,
) -> float:
    """Round-trip cost in bps relative to turnover (buy + sell = 2× notional)."""
    cost = compute_round_trip_cost(notional_inr, costs, is_intraday)
    turnover = 2.0 * notional_inr
    return float(cost / turnover * 10_000)
