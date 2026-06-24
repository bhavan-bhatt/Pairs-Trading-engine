"""Performance metrics for backtest analytics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def sharpe_ratio(
    returns: pd.Series,
    rf: pd.Series,
    periods_per_year: int = 252,
) -> float:
    """Annualized Sharpe with daily-frequency rf. Don't forget to align indices."""
    aligned = pd.concat([returns, rf], axis=1).dropna()
    if aligned.empty:
        return 0.0
    excess = aligned.iloc[:, 0] - aligned.iloc[:, 1]
    std = excess.std(ddof=1)
    if std == 0 or np.isnan(std):
        return 0.0
    return float(excess.mean() / std * np.sqrt(periods_per_year))


def sortino_ratio(
    returns: pd.Series,
    rf: pd.Series,
    periods_per_year: int = 252,
) -> float:
    """Downside-deviation denominator."""
    aligned = pd.concat([returns, rf], axis=1).dropna()
    if aligned.empty:
        return 0.0
    excess = aligned.iloc[:, 0] - aligned.iloc[:, 1]
    downside = excess[excess < 0]
    if len(downside) == 0:
        return 0.0
    dd_std = downside.std(ddof=1)
    if dd_std == 0:
        return 0.0
    return float(excess.mean() / dd_std * np.sqrt(periods_per_year))


def max_drawdown(equity_curve: pd.Series) -> tuple[float, pd.Timestamp, pd.Timestamp]:
    """Returns (max_dd, peak_date, trough_date)."""
    if equity_curve.empty:
        return 0.0, pd.NaT, pd.NaT
    running_max = equity_curve.cummax()
    dd = (equity_curve - running_max) / running_max.replace(0, np.nan)
    trough_idx = dd.idxmin()
    max_dd = float(dd.min())
    peak_idx = equity_curve.loc[:trough_idx].idxmax()
    return max_dd, peak_idx, trough_idx


def calmar_ratio(returns: pd.Series, periods_per_year: int = 252) -> float:
    """Annualized return / |max drawdown|."""
    if returns.empty:
        return 0.0
    equity = (1 + returns).cumprod()
    max_dd, _, _ = max_drawdown(equity)
    if max_dd == 0:
        return 0.0
    ann_ret = float(returns.mean() * periods_per_year)
    return ann_ret / abs(max_dd)


def deflated_sharpe_ratio(
    observed_sharpe: float,
    n_trials: int,
    sharpe_std: float,
    skew: float,
    kurt: float,
    n_obs: int,
) -> float:
    """
    Bailey & López de Prado (2014). Probabilistic Sharpe ratio adjusted for
    selection bias and non-normality.
    """
    if n_obs <= 1 or sharpe_std <= 0:
        return 0.0

    sr_star = observed_sharpe * np.sqrt(1 - skew * observed_sharpe + (kurt - 1) / 4 * observed_sharpe**2)
    euler = 0.5772156649
    expected_max_sr = sharpe_std * (
        (1 - euler) * stats.norm.ppf(1 - 1 / max(n_trials, 1))
        + euler * stats.norm.ppf(1 - 1 / (max(n_trials, 1) * np.e))
    )
    denom = sharpe_std * np.sqrt(n_obs)
    if denom == 0:
        return 0.0
    z = (sr_star - expected_max_sr) / denom
    return float(stats.norm.cdf(z))


def information_ratio(returns: pd.Series, benchmark: pd.Series) -> float:
    """vs Bank Nifty."""
    aligned = pd.concat([returns, benchmark], axis=1).dropna()
    if aligned.empty:
        return 0.0
    active = aligned.iloc[:, 0] - aligned.iloc[:, 1]
    te = active.std(ddof=1)
    if te == 0:
        return 0.0
    return float(active.mean() / te * np.sqrt(252))


def turnover(positions: pd.DataFrame) -> float:
    """Average absolute change in position weights per day."""
    if positions.empty or "direction" not in positions.columns:
        return 0.0
    daily = positions.groupby("date")["direction"].apply(lambda s: s.abs().sum())
    return float(daily.diff().abs().mean())
