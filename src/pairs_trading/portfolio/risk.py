"""Portfolio-level risk controls."""

from __future__ import annotations

import numpy as np
import pandas as pd


def position_stop_loss(pnl_pair: float, stop_pct: float, notional: float) -> bool:
    """Triggers if running pair P&L exceeds stop_pct * notional (loss)."""
    if notional <= 0:
        return False
    return pnl_pair < -abs(stop_pct) * notional


def portfolio_drawdown_kill(equity_curve: pd.Series, max_dd: float = 0.15) -> bool:
    """If portfolio drawdown exceeds max_dd, halt all new entries."""
    if equity_curve.empty:
        return False
    running_max = equity_curve.cummax()
    dd = (equity_curve - running_max) / running_max.replace(0, np.nan)
    current_dd = float(dd.iloc[-1])
    return current_dd <= -abs(max_dd)


def correlation_check(
    active_pairs: list[tuple[str, str]],
    spreads: pd.DataFrame,
    threshold: float = 0.7,
) -> list[tuple[str, str]]:
    """
    If two active pair spreads are highly correlated, drop the later pair.
    Returns filtered list with max-correlation constraint enforced.
    """
    if len(active_pairs) <= 1:
        return active_pairs

    kept: list[tuple[str, str]] = []
    for pair in active_pairs:
        if pair not in spreads.columns:
            continue
        too_correlated = False
        for existing in kept:
            if existing not in spreads.columns:
                continue
            aligned = spreads[[pair, existing]].dropna()
            if len(aligned) < 20:
                continue
            corr = abs(float(aligned.iloc[:, 0].corr(aligned.iloc[:, 1])))
            if corr > threshold:
                too_correlated = True
                break
        if not too_correlated:
            kept.append(pair)
    return kept
