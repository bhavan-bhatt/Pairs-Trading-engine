"""Vectorized day-by-day pairs trading backtest."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional

import numpy as np
import pandas as pd

from pairs_trading.execution.costs import IndianEquityCosts, _leg_cost
from pairs_trading.execution.slippage import apply_execution_price, linear_slippage
from pairs_trading.portfolio.risk import correlation_check, portfolio_drawdown_kill
from pairs_trading.portfolio.sizing import (
    fixed_notional_sizing,
    shares_from_notional,
    vol_target_sizing,
)


@dataclass
class BacktestConfig:
    initial_capital: float = 1_000_000.0
    leverage: float = 1.0
    sizing_method: Literal["fixed", "vol_target"] = "vol_target"
    target_annual_vol: float = 0.10
    cost_model: IndianEquityCosts = field(default_factory=IndianEquityCosts.zerodha_delivery)
    slippage_model: Literal["linear", "none"] = "linear"
    slippage_k: float = 0.1
    rebalance_freq: str = "D"
    allow_overnight: bool = True
    max_active_pairs: int = 3
    max_drawdown_kill: float = 0.15
    correlation_threshold: float = 0.7
    execution_lag: int = 1  # fill N days after signal (1 = next-day open)
    use_lookahead: bool = False  # intentional bug for demonstration
    is_intraday: bool = False
    position_stop_pct: float = 0.05


@dataclass
class BacktestResult:
    equity_curve: pd.Series
    returns: pd.Series
    trades: pd.DataFrame
    positions: pd.DataFrame
    pair_attribution: pd.DataFrame
    metadata: dict


@dataclass
class _OpenPosition:
    pair: tuple[str, str]
    direction: int
    entry_date: pd.Timestamp
    y_sym: str
    x_sym: str
    y_shares: int
    x_shares: int
    beta: float
    notional: float
    entry_cost: float


def _get_exec_price(
    prices_open: pd.DataFrame,
    prices_close: pd.DataFrame,
    symbol: str,
    date: pd.Timestamp,
    side: str,
    slippage_bps: float,
    use_close: bool,
) -> float:
    px = (
        prices_close.at[date, symbol]
        if use_close
        else prices_open.at[date, symbol]
    )
    if pd.isna(px):
        px = prices_close.at[date, symbol]
    return apply_execution_price(float(px), side, slippage_bps)


def _leg_slippage_bps(
    shares: int,
    adv: float,
    config: BacktestConfig,
) -> float:
    if config.slippage_model == "none" or shares <= 0:
        return 0.0
    return linear_slippage(shares, adv, k=config.slippage_k)


def _open_pair_position(
    pair: tuple[str, str],
    direction: int,
    date: pd.Timestamp,
    y_sym: str,
    x_sym: str,
    beta: float,
    notional: float,
    prices_open: pd.DataFrame,
    prices_close: pd.DataFrame,
    adv: dict[str, float],
    config: BacktestConfig,
) -> tuple[_OpenPosition, float]:
    """Open spread position; return position and entry cost."""
    y_price = float(prices_open.at[date, y_sym])
    x_price = float(prices_open.at[date, x_sym])
    if y_price <= 0 or x_price <= 0:
        raise ValueError(f"Invalid prices for {pair} on {date}")

    y_notional = notional / (1.0 + abs(beta))
    x_notional = notional - y_notional

    y_shares = shares_from_notional(y_notional, y_price)
    x_shares = shares_from_notional(x_notional, x_price)
    if y_shares == 0 or x_shares == 0:
        y_shares = max(shares_from_notional(notional / 2, y_price), 1)
        x_shares = max(shares_from_notional(notional / 2, x_price), 1)

    total_cost = 0.0
    if direction == 1:  # long spread: long y, short x
        legs = [("buy", y_sym, y_shares, y_notional), ("sell", x_sym, x_shares, x_notional)]
    else:  # short spread: short y, long x
        legs = [("sell", y_sym, y_shares, y_notional), ("buy", x_sym, x_shares, x_notional)]

    for side, sym, shares, leg_notional in legs:
        slip = _leg_slippage_bps(shares, adv.get(sym, 1e7), config)
        fill = _get_exec_price(
            prices_open, prices_close, sym, date, side, slip, use_close=False
        )
        actual_notional = fill * shares
        total_cost += _leg_cost(actual_notional, config.cost_model, side, config.is_intraday)

    pos = _OpenPosition(
        pair=pair,
        direction=direction,
        entry_date=date,
        y_sym=y_sym,
        x_sym=x_sym,
        y_shares=y_shares,
        x_shares=x_shares,
        beta=beta,
        notional=notional,
        entry_cost=total_cost,
    )
    return pos, total_cost


def _close_pair_position(
    pos: _OpenPosition,
    date: pd.Timestamp,
    prices_open: pd.DataFrame,
    prices_close: pd.DataFrame,
    adv: dict[str, float],
    config: BacktestConfig,
) -> tuple[float, float]:
    """Close position; return (gross_pnl, exit_cost)."""
    entry_y = float(prices_open.at[pos.entry_date, pos.y_sym])
    entry_x = float(prices_open.at[pos.entry_date, pos.x_sym])

    if pos.direction == 1:
        y_side, x_side = "sell", "buy"
    else:
        y_side, x_side = "buy", "sell"

    y_slip = _leg_slippage_bps(pos.y_shares, adv.get(pos.y_sym, 1e7), config)
    x_slip = _leg_slippage_bps(pos.x_shares, adv.get(pos.x_sym, 1e7), config)
    y_exit = _get_exec_price(
        prices_open, prices_close, pos.y_sym, date, y_side, y_slip, use_close=False
    )
    x_exit = _get_exec_price(
        prices_open, prices_close, pos.x_sym, date, x_side, x_slip, use_close=False
    )

    y_notional = y_exit * pos.y_shares
    x_notional = x_exit * pos.x_shares
    exit_cost = _leg_cost(y_notional, config.cost_model, y_side, config.is_intraday)
    exit_cost += _leg_cost(x_notional, config.cost_model, x_side, config.is_intraday)

    if pos.direction == 1:
        gross = (y_exit - entry_y) * pos.y_shares + (entry_x - x_exit) * pos.x_shares
    else:
        gross = (entry_y - y_exit) * pos.y_shares + (x_exit - entry_x) * pos.x_shares

    return gross, exit_cost


def _mark_to_market(
    pos: _OpenPosition,
    date: pd.Timestamp,
    prices_close: pd.DataFrame,
) -> float:
    y_px = float(prices_close.at[date, pos.y_sym])
    x_px = float(prices_close.at[date, pos.x_sym])
    entry_y = float(prices_close.at[pos.entry_date, pos.y_sym])
    entry_x = float(prices_close.at[pos.entry_date, pos.x_sym])

    if pos.direction == 1:
        return (y_px - entry_y) * pos.y_shares - (x_px - entry_x) * pos.x_shares
    return (entry_y - y_px) * pos.y_shares - (entry_x - x_px) * pos.x_shares


def run_backtest(
    pair_signals: dict[tuple[str, str], pd.DataFrame],
    pair_betas: dict[tuple[str, str], pd.Series],
    prices: pd.DataFrame,
    config: BacktestConfig,
    pair_legs: Optional[dict[tuple[str, str], tuple[str, str]]] = None,
    prices_open: Optional[pd.DataFrame] = None,
    spread_returns: Optional[dict[tuple[str, str], pd.Series]] = None,
    adv_shares: Optional[dict[str, float]] = None,
) -> BacktestResult:
    """
    Day-by-day simulation. Signal at close t → fill at open t+execution_lag (unless use_lookahead).

    pair_legs maps pair → (y_symbol, x_symbol). If omitted, inferred from pair tuple order.
    """
    prices_close = prices.sort_index()
    if prices_open is None:
        prices_open = prices_close.shift(1).bfill()
    else:
        prices_open = prices_open.sort_index()

    dates = prices_close.index
    adv = adv_shares or {col: 5e6 for col in prices_close.columns}

    cash = config.initial_capital
    equity_history: list[float] = []
    open_positions: dict[tuple[str, str], _OpenPosition] = {}
    trades: list[dict] = []
    position_rows: list[dict] = []
    pair_pnl: dict[tuple[str, str], float] = {p: 0.0 for p in pair_signals}

    pending_entries: list[dict] = []
    pending_exits: list[tuple[str, str]] = []

    for i, date in enumerate(dates):
        equity_curve_so_far = pd.Series(equity_history, index=dates[:i]) if i else pd.Series(dtype=float)
        halted = (
            portfolio_drawdown_kill(equity_curve_so_far, config.max_drawdown_kill)
            if i > 20
            else False
        )

        # Execute pending exits at today's open
        for pair in list(pending_exits):
            if pair not in open_positions:
                continue
            pos = open_positions.pop(pair)
            gross, exit_cost = _close_pair_position(
                pos, date, prices_open, prices_close, adv, config
            )
            net = gross - pos.entry_cost - exit_cost
            cash += net
            pair_pnl[pair] = pair_pnl.get(pair, 0.0) + net
            trades.append(
                {
                    "pair": pair,
                    "entry_date": pos.entry_date,
                    "exit_date": date,
                    "direction": pos.direction,
                    "gross_pnl": gross,
                    "costs": pos.entry_cost + exit_cost,
                    "net_pnl": net,
                    "notional": pos.notional,
                }
            )
        pending_exits.clear()

        # Execute pending entries
        active_after_exit = list(open_positions.keys())
        if not halted:
            for entry in pending_entries:
                pair = entry["pair"]
                if pair in open_positions:
                    continue
                if len(open_positions) >= config.max_active_pairs:
                    break
                active_spreads = pd.DataFrame(
                    {p: pair_signals[p]["position"] for p in open_positions if p in pair_signals}
                )
                if len(active_spreads.columns) > 0:
                    allowed = correlation_check(
                        active_after_exit + [pair],
                        active_spreads,
                        config.correlation_threshold,
                    )
                    if pair not in allowed:
                        continue

                try:
                    pos, entry_cost = _open_pair_position(
                        pair=pair,
                        direction=entry["direction"],
                        date=date,
                        y_sym=entry["y_sym"],
                        x_sym=entry["x_sym"],
                        beta=entry["beta"],
                        notional=entry["notional"],
                        prices_open=prices_open,
                        prices_close=prices_close,
                        adv=adv,
                        config=config,
                    )
                except (ValueError, KeyError):
                    continue
                cash -= entry_cost
                open_positions[pair] = pos
        pending_entries.clear()

        # Read signals — lag unless lookahead bug enabled
        signal_idx = i if config.use_lookahead else i - config.execution_lag
        if signal_idx >= 0:
            sig_date = dates[signal_idx]
            for pair, sig_df in pair_signals.items():
                if sig_date not in sig_df.index:
                    continue
                row = sig_df.loc[sig_date]
                y_sym, x_sym = (
                    pair_legs[pair] if pair_legs else (pair[0], pair[1])
                )
                beta_s = pair_betas.get(pair)
                beta = float(beta_s.loc[sig_date]) if beta_s is not None and sig_date in beta_s.index else 1.0

                if pair in open_positions:
                    if row.get("exit_signal") or row.get("stop_signal"):
                        if pair not in pending_exits:
                            pending_exits.append(pair)
                elif not halted and row.get("entry_signal"):
                    n_active = max(len(open_positions) + len(pending_entries), 1)
                    base_notional = fixed_notional_sizing(
                        cash, n_active, config.leverage
                    )
                    if config.sizing_method == "vol_target" and spread_returns:
                        sr = spread_returns.get(pair)
                        if sr is not None:
                            hist = sr.loc[:sig_date].iloc[-252:]
                            scale = vol_target_sizing(hist, config.target_annual_vol)
                            base_notional *= scale
                    pending_entries.append(
                        {
                            "pair": pair,
                            "direction": int(row["position"]),
                            "y_sym": y_sym,
                            "x_sym": x_sym,
                            "beta": beta,
                            "notional": base_notional,
                        }
                    )

        # Mark-to-market
        mtm = sum(
            _mark_to_market(pos, date, prices_close) for pos in open_positions.values()
        )
        equity = cash + mtm
        equity_history.append(equity)

        for pair, pos in open_positions.items():
            position_rows.append(
                {
                    "date": date,
                    "pair": pair,
                    "direction": pos.direction,
                    "y_shares": pos.y_shares,
                    "x_shares": pos.x_shares,
                    "mtm_pnl": _mark_to_market(pos, date, prices_close),
                }
            )

    equity_series = pd.Series(equity_history, index=dates, name="equity")
    returns = equity_series.pct_change().fillna(0.0)
    trades_df = pd.DataFrame(trades)
    positions_df = pd.DataFrame(position_rows)
    attribution = pd.DataFrame(
        [{"pair": p, "net_pnl": v} for p, v in pair_pnl.items()]
    )

    total_costs = float(trades_df["costs"].sum()) if not trades_df.empty and "costs" in trades_df else 0.0

    return BacktestResult(
        equity_curve=equity_series,
        returns=returns,
        trades=trades_df,
        positions=positions_df,
        pair_attribution=attribution,
        metadata={
            "initial_capital": config.initial_capital,
            "final_equity": float(equity_series.iloc[-1]),
            "total_costs": total_costs,
            "n_trades": len(trades_df),
            "use_lookahead": config.use_lookahead,
        },
    )
