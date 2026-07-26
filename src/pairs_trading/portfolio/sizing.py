"""Position sizing utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd

PERIODS_PER_YEAR = 252
MAX_LEVERAGE = 3.0
MIN_VOL_SCALE = 0.5
MAX_VOL_SCALE = 4.0


def fixed_notional_sizing(
    capital_inr: float, n_pairs: int, leverage: float = 1.0
) -> float:
    """Equal-notional allocation across active pairs."""
    if n_pairs <= 0:
        return 0.0
    return float(capital_inr * leverage / n_pairs)


def spread_diff_vol(spread: pd.Series, lookback: int = 252) -> float:
    """Realized daily volatility of spread changes (robust vs pct_change near zero)."""
    clean = spread.dropna()
    if len(clean) < 10:
        return np.nan
    diffs = clean.diff().iloc[-lookback:]
    diffs = diffs.dropna()
    if len(diffs) < 5:
        return np.nan
    return float(diffs.std(ddof=1))


def vol_target_sizing(
    spread: pd.Series,
    capital_inr: float,
    target_annual_vol: float = 0.10,
    periods_per_year: int = PERIODS_PER_YEAR,
    lookback: int = 252,
) -> float:
    """
    Scale notional so spread P&L contributes ~target_annual_vol to portfolio.
    Uses spread diff vol, not pct_change (which blows up when spread ≈ 0).
    """
    spread_std = spread_diff_vol(spread, lookback=lookback)
    if spread_std is None or np.isnan(spread_std) or spread_std <= 0:
        return fixed_notional_sizing(capital_inr, 1)

    target_daily = target_annual_vol / np.sqrt(periods_per_year)
    # Approx: daily spread P&L std ≈ notional * (spread_std / avg_price_level)
    # Use spread level to normalize — notional scales inversely with spread diff vol
    avg_level = float(spread.iloc[-lookback:].abs().mean()) if len(spread) else 1.0
    avg_level = max(avg_level, 1e-4)
    notional = capital_inr * target_daily / (spread_std / avg_level)
    equal_weight = fixed_notional_sizing(capital_inr, 1)
    scale = notional / equal_weight if equal_weight > 0 else 1.0
    scale = float(np.clip(scale, MIN_VOL_SCALE, MAX_VOL_SCALE))
    return equal_weight * scale


def kelly_fractional_sizing(
    expected_edge: float, variance: float, kelly_fraction: float = 0.25
) -> float:
    """Fractional Kelly with 3x leverage cap."""
    if variance <= 0:
        return 0.0
    full_kelly = expected_edge / variance
    return float(max(0.0, min(kelly_fraction * full_kelly, MAX_LEVERAGE)))


def shares_from_notional(
    notional_inr: float, price: float, lot_size: int = 1
) -> int:
    """Round to nearest lot."""
    if price <= 0 or notional_inr <= 0:
        return 0
    raw = int(notional_inr / price)
    if lot_size <= 1:
        return max(raw, 0)
    lots = max(raw // lot_size, 0)
    return lots * lot_size


def compute_pair_notional(
    capital_inr: float,
    n_pairs: int,
    spread: pd.Series,
    as_of: pd.Timestamp,
    method: str = "vol_target",
    target_annual_vol: float = 0.10,
    leverage: float = 1.0,
    min_notional_frac: float = 0.08,
    max_notional_frac: float = 0.35,
) -> float:
    """Compute per-pair notional with floor and ceiling as fraction of capital."""
    hist = spread.loc[:as_of].dropna()
    if hist.empty:
        hist = spread.dropna()
    n = max(n_pairs, 1)
    floor = capital_inr * min_notional_frac / n
    ceiling = capital_inr * max_notional_frac / n

    if method == "fixed":
        base = fixed_notional_sizing(capital_inr, n, leverage)
    else:
        base = vol_target_sizing(hist, capital_inr, target_annual_vol)

    return float(np.clip(base, floor, ceiling))
