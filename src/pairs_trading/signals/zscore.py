"""Z-score based trading signals with look-ahead protection."""

from __future__ import annotations

from typing import Optional

import pandas as pd

from pairs_trading.stats.ou_process import OUParams


def rolling_zscore(
    spread: pd.Series,
    lookback: int,
    min_periods: Optional[int] = None,
) -> pd.Series:
    """
    z_t = (spread_t - mean_{t-lookback:t-1}) / std_{t-lookback:t-1}

    CRITICAL: use [t-lookback, t-1] not [t-lookback, t] to avoid look-ahead.
    Use rolling().shift(1) pattern in pandas.
    """
    if min_periods is None:
        min_periods = max(lookback // 2, 5)

    rolling_mean = spread.rolling(lookback, min_periods=min_periods).mean().shift(1)
    rolling_std = spread.rolling(lookback, min_periods=min_periods).std().shift(1)
    z = (spread - rolling_mean) / rolling_std.replace(0, pd.NA)
    return z.rename("zscore")


def halflife_calibrated_zscore(
    spread: pd.Series,
    ou_params: OUParams,
    scale: float = 4.0,
    min_lookback: int = 10,
) -> pd.Series:
    """
    Lookback = scale * half_life. Theoretical justification: with lookback ≈ 4τ,
    the rolling stats span ~4 half-lives → enough samples to estimate mean/std,
    not so many that you're averaging across regime changes.
    """
    lookback = max(int(scale * ou_params.half_life), min_lookback)
    return rolling_zscore(spread, lookback=lookback)


def generate_signals(
    zscore: pd.Series,
    entry_threshold: float = 2.0,
    exit_threshold: float = 0.5,
    stop_loss_z: float = 4.0,
    entry_allow: pd.Series | None = None,
) -> pd.DataFrame:
    """
    Returns DataFrame with columns:
      - position: int in {-1, 0, +1}  (short spread, flat, long spread)
                  +1 means: long y, short β*x (i.e., spread is below its mean)
      - entry_signal: bool
      - exit_signal: bool
      - stop_signal: bool

    Rules:
      - Enter LONG when z < -entry_threshold
      - Enter SHORT when z > +entry_threshold
      - Exit when |z| < exit_threshold (reversion completed)
      - Stop-loss exit when |z| > stop_loss_z (relationship may be broken)
    """
    position = 0
    positions = []
    entry_signals = []
    exit_signals = []
    stop_signals = []

    for dt, z in zscore.items():
        entry = False
        exit_sig = False
        stop = False
        allow_entry = True
        if entry_allow is not None and dt in entry_allow.index:
            allow_entry = bool(entry_allow.loc[dt])

        if pd.isna(z):
            positions.append(position)
            entry_signals.append(False)
            exit_signals.append(False)
            stop_signals.append(False)
            continue

        if position == 0:
            if allow_entry and z < -entry_threshold:
                position = 1
                entry = True
            elif allow_entry and z > entry_threshold:
                position = -1
                entry = True
        elif position == 1:
            if abs(z) > stop_loss_z and z < 0:
                position = 0
                stop = True
            elif abs(z) < exit_threshold:
                position = 0
                exit_sig = True
        elif position == -1:
            if abs(z) > stop_loss_z and z > 0:
                position = 0
                stop = True
            elif abs(z) < exit_threshold:
                position = 0
                exit_sig = True

        positions.append(position)
        entry_signals.append(entry)
        exit_signals.append(exit_sig)
        stop_signals.append(stop)

    return pd.DataFrame(
        {
            "position": positions,
            "entry_signal": entry_signals,
            "exit_signal": exit_signals,
            "stop_signal": stop_signals,
        },
        index=zscore.index,
    )


def apply_momentum_entry_filter(
    signals: pd.DataFrame,
    zscore: pd.Series,
    momentum_days: int = 3,
    entry_threshold: float = 2.0,
    exit_threshold: float = 0.5,
    stop_loss_z: float = 4.0,
) -> pd.DataFrame:
    """
    Keep only entries where z-score momentum confirms mean reversion.
    Long spread: z < 0 and z rising; Short spread: z > 0 and z falling.
    """
    z_mom = zscore.diff(momentum_days)
    entry_allow = pd.Series(True, index=zscore.index)
    for idx in zscore.index:
        z = zscore.loc[idx]
        if pd.isna(z) or abs(z) <= entry_threshold:
            continue
        mom = z_mom.loc[idx] if idx in z_mom.index else 0
        if pd.isna(mom):
            entry_allow.loc[idx] = False
            continue
        if z < -entry_threshold and not (z < 0 and mom > 0):
            entry_allow.loc[idx] = False
        elif z > entry_threshold and not (z > 0 and mom < 0):
            entry_allow.loc[idx] = False
    return generate_signals(
        zscore,
        entry_threshold=entry_threshold,
        exit_threshold=exit_threshold,
        stop_loss_z=stop_loss_z,
        entry_allow=entry_allow,
    )
