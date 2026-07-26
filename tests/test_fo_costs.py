"""Tests for F&O cost model."""

import pytest

from pairs_trading.execution.costs import (
    IndianFOCosts,
    compute_fo_round_trip_cost,
    compute_fo_vs_cash_comparison,
)


def test_fo_round_trip_breakdown_keys():
    result = compute_fo_round_trip_cost(
        notional_inr=1_000_000,
        lot_size=50,
        n_lots=2,
        costs=IndianFOCosts(),
    )
    assert set(result.keys()) == {
        "brokerage",
        "stt",
        "exchange",
        "sebi",
        "gst",
        "total",
        "total_bps",
    }
    assert result["brokerage"] == pytest.approx(40.0)
    assert result["total"] > 0


def test_fo_cheaper_than_cash():
    """F&O round trip should cost materially less than cash delivery (STT + stamp)."""
    notional = 1_000_000
    table = compute_fo_vs_cash_comparison(notional, lot_size=50, n_lots=1)
    cash_total = table.loc[table["Leg"] == "Total", "Cash (delivery)"].iloc[0]
    fo_total = table.loc[table["Leg"] == "Total", "F&O (futures)"].iloc[0]
    savings = table.loc[table["Leg"] == "Total", "Savings"].iloc[0]
    assert fo_total < cash_total
    assert savings > 5.0
    # STT alone: 10 bps cash vs 1.25 bps F&O on ₹10L notional
    stt_row = table.loc[table["Leg"] == "STT"].iloc[0]
    assert stt_row["Cash (delivery)"] > stt_row["F&O (futures)"] * 5
