"""Data quality validation utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd


def check_no_lookahead(df: pd.DataFrame, as_of: pd.Timestamp) -> bool:
    """Assert no row beyond `as_of` is present. Used in walk-forward."""
    if not isinstance(df.index, pd.DatetimeIndex):
        if "date" in df.columns:
            dates = pd.to_datetime(df["date"])
        else:
            raise ValueError("DataFrame must have DatetimeIndex or 'date' column")
    else:
        dates = df.index

    return dates.max() <= pd.Timestamp(as_of)


def detect_outliers(prices: pd.Series, n_sigma: float = 8.0) -> pd.Series:
    """
    Flag days where log-return deviates > n_sigma from rolling mean.
    Returns a boolean Series (True = suspicious).
    Used to catch stock-split errors and bad ticks, not to remove real shocks.
    """
    log_ret = np.log(prices / prices.shift(1))
    rolling_mean = log_ret.rolling(20, min_periods=5).mean()
    rolling_std = log_ret.rolling(20, min_periods=5).std()
    z = (log_ret - rolling_mean) / rolling_std.replace(0, np.nan)
    return (z.abs() > n_sigma).fillna(False)


def report_missing_days(
    df: pd.DataFrame, calendar: pd.DatetimeIndex
) -> pd.DataFrame:
    """Per-symbol summary of missing trading days vs. NSE calendar."""
    if "symbol" in df.columns and "date" in df.columns:
        grouped = df.groupby("symbol")["date"].apply(lambda s: set(pd.to_datetime(s)))
    elif isinstance(df.columns, pd.Index):
        grouped = {col: set(df.index[df[col].notna()]) for col in df.columns}
    else:
        raise ValueError("Unsupported DataFrame format")

    rows = []
    expected = set(calendar)
    for symbol, present in grouped.items():
        missing = expected - present
        rows.append(
            {
                "symbol": symbol,
                "expected_days": len(expected),
                "present_days": len(present & expected),
                "missing_days": len(missing),
                "missing_pct": len(missing) / len(expected) if expected else 0.0,
            }
        )
    return pd.DataFrame(rows).sort_values("missing_pct", ascending=False)
