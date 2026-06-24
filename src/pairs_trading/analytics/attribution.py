"""Pair-level P&L attribution."""

from __future__ import annotations

import pandas as pd

from pairs_trading.backtest.engine import BacktestResult


def pair_attribution_summary(result: BacktestResult) -> pd.DataFrame:
    """Aggregate trade-level P&L by pair."""
    if result.trades.empty:
        return result.pair_attribution
    trades = result.trades.copy()
    trades["pair_key"] = trades["pair"].apply(
        lambda p: f"{p[0]}|{p[1]}" if isinstance(p, (tuple, list)) else str(p)
    )
    return (
        trades.groupby("pair_key")
        .agg(
            net_pnl=("net_pnl", "sum"),
            n_trades=("net_pnl", "count"),
            win_rate=("net_pnl", lambda s: (s > 0).mean()),
            avg_pnl=("net_pnl", "mean"),
        )
        .reset_index()
        .sort_values("net_pnl", ascending=False)
    )
