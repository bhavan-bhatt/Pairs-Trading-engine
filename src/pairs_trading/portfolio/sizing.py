"""Position sizing utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd

PERIODS_PER_YEAR = 252
MAX_LEVERAGE = 3.0


def fixed_notional_sizing(
    capital_inr: float, n_pairs: int, leverage: float = 1.0
) -> float:
    """Equal-notional allocation across active pairs."""
    if n_pairs <= 0:
        return 0.0
    return float(capital_inr * leverage / n_pairs)


def vol_target_sizing(
    spread_returns: pd.Series,
    target_annual_vol: float = 0.10,
    periods_per_year: int = PERIODS_PER_YEAR,
) -> float:
    """
    Scale position size so each pair contributes target_annual_vol to the portfolio.
    size = target_vol / realized_vol(spread_returns)
    Cap leverage at 3x.
    """
    clean = spread_returns.dropna()
    if len(clean) < 5:
        return 1.0
    realized = float(clean.std(ddof=1) * np.sqrt(periods_per_year))
    if realized <= 0:
        return 1.0
    scale = target_annual_vol / realized
    return float(min(scale, MAX_LEVERAGE))


def kelly_fractional_sizing(
    expected_edge: float, variance: float, kelly_fraction: float = 0.25
) -> float:
    """
    Fractional Kelly: f* = kelly_fraction * (edge / variance).
    Use kelly_fraction = 0.25 (quarter-Kelly) — full Kelly blows up in practice.
    """
    if variance <= 0:
        return 0.0
    full_kelly = expected_edge / variance
    return float(max(0.0, min(kelly_fraction * full_kelly, MAX_LEVERAGE)))


def shares_from_notional(
    notional_inr: float, price: float, lot_size: int = 1
) -> int:
    """
    Round to nearest lot. NSE equity cash market lot size is 1, but F&O has lots.
    """
    if price <= 0 or notional_inr <= 0:
        return 0
    raw = int(notional_inr / price)
    if lot_size <= 1:
        return max(raw, 0)
    lots = max(raw // lot_size, 0)
    return lots * lot_size
