"""Corporate action price adjustments."""

from __future__ import annotations

import pandas as pd


def apply_split_adjustment(prices: pd.Series, splits: pd.DataFrame) -> pd.Series:
    """
    Back-adjust prices for splits. `splits` has columns [ex_date, ratio].
    All prices BEFORE ex_date get divided by ratio.
    """
    adjusted = prices.copy().astype(float)
    if splits.empty:
        return adjusted

    splits = splits.sort_values("ex_date")
    for _, row in splits.iterrows():
        ex_date = pd.Timestamp(row["ex_date"])
        ratio = float(row["ratio"])
        mask = adjusted.index < ex_date
        adjusted.loc[mask] /= ratio

    return adjusted


def apply_dividend_adjustment(
    prices: pd.Series, dividends: pd.DataFrame
) -> pd.Series:
    """
    Standard CRSP-style total-return adjustment.
    Formula: P_adj(t) = P(t) * Π(1 - D_i/P(ex_i-1)) for all dividends after t.
    """
    adjusted = prices.copy().astype(float)
    if dividends.empty:
        return adjusted

    dividends = dividends.sort_values("ex_date", ascending=False)
    for _, row in dividends.iterrows():
        ex_date = pd.Timestamp(row["ex_date"])
        div = float(row["dividend"])
        prior_idx = adjusted.index[adjusted.index < ex_date]
        if len(prior_idx) == 0:
            continue
        prior_price = adjusted.loc[prior_idx[-1]]
        if prior_price <= 0:
            continue
        factor = 1.0 - div / prior_price
        adjusted.loc[adjusted.index < ex_date] *= factor

    return adjusted
