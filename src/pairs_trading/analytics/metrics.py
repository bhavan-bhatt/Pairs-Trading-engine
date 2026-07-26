"""Performance metrics for backtest analytics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def _excess_returns(
    returns: pd.Series,
    rf: pd.Series,
    active_mask: pd.Series | None = None,
) -> pd.Series:
    """Excess returns; rf applied only on active (invested) days when mask provided."""
    aligned = pd.concat([returns, rf], axis=1).dropna()
    if aligned.empty:
        return pd.Series(dtype=float)
    ret = aligned.iloc[:, 0]
    rf_aligned = aligned.iloc[:, 1]
    if active_mask is not None:
        mask = active_mask.reindex(ret.index).fillna(False).astype(bool)
        excess = ret.copy()
        excess.loc[mask] = ret.loc[mask] - rf_aligned.loc[mask]
        return excess
    return ret - rf_aligned


def active_days_mask(
    returns: pd.Series,
    positions: pd.DataFrame | None = None,
    threshold: float = 1e-7,
) -> pd.Series:
    """True on days with open positions or material equity change."""
    if positions is not None and not positions.empty and "date" in positions.columns:
        active_dates = set(pd.to_datetime(positions["date"]))
        mask = pd.Series(returns.index.isin(active_dates), index=returns.index)
        return mask | (returns.abs() > threshold)
    return returns.abs() > threshold


def sharpe_ratio(
    returns: pd.Series,
    rf: pd.Series,
    periods_per_year: int = 252,
    active_mask: pd.Series | None = None,
) -> float:
    """Annualized Sharpe; rf subtracted only on invested days when active_mask given."""
    excess = _excess_returns(returns, rf, active_mask)
    if active_mask is not None:
        excess = excess[active_mask.reindex(excess.index).fillna(False)]
    if len(excess) < 5:
        return 0.0
    std = excess.std(ddof=1)
    if std == 0 or np.isnan(std):
        return 0.0
    return float(excess.mean() / std * np.sqrt(periods_per_year))


def sortino_ratio(
    returns: pd.Series,
    rf: pd.Series,
    periods_per_year: int = 252,
    active_mask: pd.Series | None = None,
) -> float:
    """Downside-deviation Sharpe on active days."""
    excess = _excess_returns(returns, rf, active_mask)
    if active_mask is not None:
        excess = excess[active_mask.reindex(excess.index).fillna(False)]
    downside = excess[excess < 0]
    if len(downside) < 2:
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
    sharpe_std: float = 1.0,
    skew: float = 0.0,
    kurt: float = 3.0,
    n_obs: int = 252,
) -> float:
    """Bailey & López de Prado probabilistic Sharpe ratio."""
    if n_obs <= 1:
        return 0.0
    sr_star = observed_sharpe * np.sqrt(
        1 - skew * observed_sharpe + (kurt - 1) / 4 * observed_sharpe**2
    )
    euler = 0.5772156649
    expected_max_sr = sharpe_std * (
        (1 - euler) * stats.norm.ppf(1 - 1 / max(n_trials, 1))
        + euler * stats.norm.ppf(1 - 1 / (max(n_trials, 1) * np.e))
    )
    z = (sr_star - expected_max_sr) / max(sharpe_std / np.sqrt(n_obs), 1e-8)
    return float(stats.norm.cdf(z))


def information_ratio(returns: pd.Series, benchmark: pd.Series) -> float:
    """Annualized IR vs benchmark daily returns."""
    aligned = pd.concat([returns, benchmark], axis=1).dropna()
    if aligned.empty:
        return 0.0
    active = aligned.iloc[:, 0] - aligned.iloc[:, 1]
    te = active.std(ddof=1)
    if te == 0:
        return 0.0
    return float(active.mean() / te * np.sqrt(252))


def turnover(positions: pd.DataFrame) -> float:
    """Average absolute change in position count per day."""
    if positions.empty or "direction" not in positions.columns:
        return 0.0
    daily = positions.groupby("date")["direction"].apply(lambda s: s.abs().sum())
    return float(daily.diff().abs().mean())


def rolling_yearly_sharpe_std(
    returns: pd.Series,
    rf: pd.Series,
    window: int = 252,
    active_mask: pd.Series | None = None,
) -> float:
    """Std dev of rolling 1Y Sharpe — walk-forward stability metric."""
    if len(returns) < window + 10:
        return np.nan
    sharpes = []
    for i in range(window, len(returns)):
        chunk = returns.iloc[i - window : i]
        rf_chunk = rf.iloc[i - window : i]
        mask_chunk = active_mask.iloc[i - window : i] if active_mask is not None else None
        sr = sharpe_ratio(chunk, rf_chunk, active_mask=mask_chunk)
        sharpes.append(sr)
    if len(sharpes) < 2:
        return np.nan
    return float(np.std(sharpes, ddof=1))


def compute_summary_metrics(
    result,
    rf: pd.Series,
    benchmark_returns: pd.Series | None = None,
    n_trials: int = 66,
) -> dict:
    """Full metrics dict for tearsheet and PRD validation."""
    from pairs_trading.backtest.engine import BacktestResult
    from pairs_trading.filters.pair_quality import beta_to_benchmark

    assert isinstance(result, BacktestResult)
    returns = result.returns
    equity = result.equity_curve
    active = active_days_mask(returns, result.positions)

    sr = sharpe_ratio(returns, rf, active_mask=active)
    excess = _excess_returns(returns, rf, active)
    active_excess = excess[active.reindex(excess.index).fillna(False)]

    skew = float(active_excess.skew()) if len(active_excess) > 3 else 0.0
    kurt = float(active_excess.kurtosis()) + 3 if len(active_excess) > 3 else 3.0
    max_dd, _, _ = max_drawdown(equity)
    dsr = deflated_sharpe_ratio(sr, n_trials=n_trials, skew=skew, kurt=kurt, n_obs=int(active.sum()))

    gross_pnl = 0.0
    if not result.trades.empty and "gross_pnl" in result.trades.columns:
        gross_pnl = float(result.trades["gross_pnl"].sum())

    metrics = {
        "sharpe": sr,
        "sortino": sortino_ratio(returns, rf, active_mask=active),
        "calmar": calmar_ratio(returns),
        "max_drawdown": max_dd,
        "deflated_sharpe": dsr,
        "total_return": float(equity.iloc[-1] / equity.iloc[0] - 1),
        "win_rate": float((result.trades["net_pnl"] > 0).mean()) if not result.trades.empty else 0.0,
        "n_trades": len(result.trades),
        "total_costs": result.metadata.get("total_costs", 0),
        "total_gross_pnl": gross_pnl,
        "avg_notional": float(result.trades["notional"].mean()) if not result.trades.empty else 0.0,
        "turnover": turnover(result.positions),
        "rolling_sharpe_std": rolling_yearly_sharpe_std(returns, rf, active_mask=active),
    }
    if benchmark_returns is not None:
        metrics["information_ratio"] = information_ratio(returns, benchmark_returns)
        metrics["beta"] = beta_to_benchmark(returns, benchmark_returns)
    return metrics
