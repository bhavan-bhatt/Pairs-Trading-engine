"""Indian equity and F&O transaction cost models."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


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


@dataclass
class IndianFOCosts:
    """
    NSE equity futures cost structure (Zerodha/discount broker, 2024 rates).
    All as fractions of notional unless noted.

    Key difference from cash equity:
      - No STT on BUY side for futures
      - STT = 0.0125% on SELL side only (vs 0.1% cash delivery)
      - No stamp duty asymmetry
      - Exchange txn charge is higher than cash (0.00188% vs 0.00297%)
      - Brokerage is flat ₹20 per order (same)
    """

    brokerage_flat_rupees: float = 20.0
    stt_sell: float = 0.000125
    exchange_txn_charge: float = 0.0000188
    sebi_charge: float = 0.000001
    gst_on_charges: float = 0.18


def _fo_leg_cost(notional_inr: float, costs: IndianFOCosts, side: str) -> float:
    side = side.lower()
    exchange = notional_inr * costs.exchange_txn_charge
    sebi = notional_inr * costs.sebi_charge
    brokerage = costs.brokerage_flat_rupees
    gst_base = brokerage + exchange + sebi
    gst = gst_base * costs.gst_on_charges
    stt = notional_inr * costs.stt_sell if side == "sell" else 0.0
    return brokerage + exchange + sebi + gst + stt


def compute_fo_round_trip_cost(
    notional_inr: float,
    lot_size: int,
    n_lots: int,
    costs: IndianFOCosts | None = None,
) -> dict:
    """
    Total INR cost for one futures round trip (buy + sell) of `n_lots`.

    Brokerage is flat ₹20 per order (not percent).  For notionals below ~₹6.67L,
    flat brokerage dominates vs 0.003% cash rates.
    """
    if notional_inr <= 0 or n_lots <= 0:
        return {
            "brokerage": 0.0,
            "stt": 0.0,
            "exchange": 0.0,
            "sebi": 0.0,
            "gst": 0.0,
            "total": 0.0,
            "total_bps": 0.0,
        }

    costs = costs or IndianFOCosts()
    _ = lot_size  # reserved for per-lot exchange tiers if NSE revises schedules

    buy_brokerage = costs.brokerage_flat_rupees
    sell_brokerage = costs.brokerage_flat_rupees
    brokerage = buy_brokerage + sell_brokerage

    exchange = notional_inr * costs.exchange_txn_charge * 2.0
    sebi = notional_inr * costs.sebi_charge * 2.0
    stt = notional_inr * costs.stt_sell

    gst_base = brokerage + exchange + sebi
    gst = gst_base * costs.gst_on_charges
    total = brokerage + stt + exchange + sebi + gst

    return {
        "brokerage": float(brokerage),
        "stt": float(stt),
        "exchange": float(exchange),
        "sebi": float(sebi),
        "gst": float(gst),
        "total": float(total),
        "total_bps": cost_in_bps(notional_inr, total),
    }


def _cash_leg_breakdown(notional_inr: float, costs: IndianEquityCosts) -> dict[str, float]:
    buy = _leg_cost(notional_inr, costs, "buy", is_intraday=False)
    sell = _leg_cost(notional_inr, costs, "sell", is_intraday=False)
    buy_stt = notional_inr * costs.stt_buy
    sell_stt = notional_inr * costs.stt_sell
    buy_stamp = notional_inr * costs.stamp_duty_buy
    buy_brokerage = _brokerage(notional_inr, costs)
    sell_brokerage = _brokerage(notional_inr, costs)
    buy_exchange = notional_inr * costs.exchange_txn_charge
    sell_exchange = notional_inr * costs.exchange_txn_charge
    buy_sebi = notional_inr * costs.sebi_charge
    sell_sebi = notional_inr * costs.sebi_charge
    buy_gst = (buy_brokerage + buy_exchange + buy_sebi) * costs.gst_on_brokerage_and_exchange
    sell_gst = (sell_brokerage + sell_exchange + sell_sebi) * costs.gst_on_brokerage_and_exchange

    return {
        "stt": buy_stt + sell_stt,
        "brokerage": buy_brokerage + sell_brokerage,
        "exchange_gst": buy_exchange + sell_exchange + buy_sebi + sell_sebi + buy_gst + sell_gst,
        "stamp_duty": buy_stamp,
        "total": buy + sell,
    }


def compute_fo_vs_cash_comparison(
    notional_inr: float,
    lot_size: int,
    n_lots: int,
    fo_costs: IndianFOCosts | None = None,
    cash_costs: IndianEquityCosts | None = None,
) -> pd.DataFrame:
    """
    Cost bridge table: cash delivery vs F&O futures (bps of single-leg notional).

    Centrepiece for explaining why cash stat-arb fails post-cost while F&O works.
    """
    fo_costs = fo_costs or IndianFOCosts()
    cash_costs = cash_costs or IndianEquityCosts.zerodha_delivery()

    fo = compute_fo_round_trip_cost(notional_inr, lot_size, n_lots, fo_costs)
    cash = _cash_leg_breakdown(notional_inr, cash_costs)

    def _bps(amount: float) -> float:
        return cost_in_bps(notional_inr, amount)

    rows = [
        {
            "Leg": "STT",
            "Cash (delivery)": _bps(cash["stt"]),
            "F&O (futures)": _bps(fo["stt"]),
            "Savings": _bps(cash["stt"] - fo["stt"]),
        },
        {
            "Leg": "Brokerage",
            "Cash (delivery)": _bps(cash["brokerage"]),
            "F&O (futures)": _bps(fo["brokerage"]),
            "Savings": _bps(cash["brokerage"] - fo["brokerage"]),
        },
        {
            "Leg": "Exchange + GST",
            "Cash (delivery)": _bps(cash["exchange_gst"]),
            "F&O (futures)": _bps(fo["exchange"] + fo["sebi"] + fo["gst"]),
            "Savings": _bps(
                cash["exchange_gst"] - (fo["exchange"] + fo["sebi"] + fo["gst"])
            ),
        },
        {
            "Leg": "Stamp duty",
            "Cash (delivery)": _bps(cash["stamp_duty"]),
            "F&O (futures)": 0.0,
            "Savings": _bps(cash["stamp_duty"]),
        },
        {
            "Leg": "Total",
            "Cash (delivery)": _bps(cash["total"]),
            "F&O (futures)": _bps(fo["total"]),
            "Savings": _bps(cash["total"] - fo["total"]),
        },
    ]
    return pd.DataFrame(rows)
