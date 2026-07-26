"""Vectorized day-by-day pairs trading backtest."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, Optional

import numpy as np
import pandas as pd

from pairs_trading.execution.costs import (
    IndianEquityCosts,
    IndianFOCosts,
    _leg_cost,
    compute_fo_round_trip_cost,
    compute_round_trip_cost,
)
from pairs_trading.execution.slippage import apply_execution_price, linear_slippage
from pairs_trading.portfolio.risk import correlation_check, portfolio_drawdown_kill
from pairs_trading.portfolio.sizing import compute_pair_notional, shares_from_notional

if TYPE_CHECKING:
    from pairs_trading.portfolio.regime_gate import RegimeGate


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
    min_notional_frac: float = 0.08
    max_notional_frac: float = 0.35
    spread_pnl_mode: bool = True  # spread-diff PnL (standard for stat-arb)
    min_holding_days: int = 3
    pair_legs: int = 2  # round-trip cost multiplier for long+short legs
    regime_gate: Optional["RegimeGate"] = None
    regime_features: Optional[pd.DataFrame] = None
    use_fo_costs: bool = False
    fo_cost_model: IndianFOCosts = field(default_factory=IndianFOCosts)
    lot_sizes: dict[str, int] = field(default_factory=dict)
    roll_schedule: Optional[pd.DataFrame] = None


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
    regime_filter_reason: Optional[str] = None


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


def _pair_entry_cost(
    notional: float,
    config: BacktestConfig,
    y_sym: str,
    x_sym: str,
    half_trip: bool = True,
) -> float:
    """Transaction cost for opening or closing one pair (both legs)."""
    if config.use_fo_costs:
        lot_y = config.lot_sizes.get(y_sym, 1)
        lot_x = config.lot_sizes.get(x_sym, 1)
        n_y = max(int(notional / max(lot_y, 1)), 1)
        n_x = max(int(notional / max(lot_x, 1)), 1)
        fo_y = compute_fo_round_trip_cost(notional / 2, lot_y, n_y, config.fo_cost_model)
        fo_x = compute_fo_round_trip_cost(notional / 2, lot_x, n_x, config.fo_cost_model)
        total = fo_y["total"] + fo_x["total"]
        return total / (1 if not half_trip else 2)

    multiplier = max(config.pair_legs, 1)
    base = compute_round_trip_cost(notional, config.cost_model) / (1 if not half_trip else 2)
    return base * multiplier


def _roll_cost_for_date(
    date: pd.Timestamp,
    config: BacktestConfig,
    y_sym: str,
    x_sym: str,
) -> float:
    """Deduct roll slippage when either leg rolls on `date`."""
    if config.roll_schedule is None or config.roll_schedule.empty:
        return 0.0
    rs = config.roll_schedule
    if date not in rs.index:
        return 0.0
    cost = 0.0
    for sym in (y_sym, x_sym):
        lot = config.lot_sizes.get(sym, 1)
        col = f"{sym}_roll_cost"
        if col in rs.columns and bool(rs.loc[date].get(f"{sym}_rolled", False)):
            cost += abs(float(rs.loc[date, col])) * lot
    return cost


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

    if config.use_fo_costs:
        total_cost = _pair_entry_cost(notional, config, y_sym, x_sym, half_trip=True)
    else:
        for side, sym, shares, leg_notional in legs:
            slip = _leg_slippage_bps(shares, adv.get(sym, 1e7), config)
            fill = _get_exec_price(
                prices_open, prices_close, sym, date, side, slip, use_close=False
            )
            actual_notional = fill * shares
            total_cost += _leg_cost(
                actual_notional, config.cost_model, side, config.is_intraday
            )

    total_cost += _roll_cost_for_date(date, config, y_sym, x_sym)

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
        regime_filter_reason=None,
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
    if config.use_fo_costs:
        exit_cost = _pair_entry_cost(pos.notional, config, pos.y_sym, pos.x_sym, half_trip=True)
    else:
        exit_cost = _leg_cost(y_notional, config.cost_model, y_side, config.is_intraday)
        exit_cost += _leg_cost(x_notional, config.cost_model, x_side, config.is_intraday)

    exit_cost += _roll_cost_for_date(date, config, pos.y_sym, pos.x_sym)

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
    pair_spreads: Optional[dict[tuple[str, str], pd.Series]] = None,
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
            net = gross - exit_cost
            cash += gross - exit_cost
            pair_pnl[pair] = pair_pnl.get(pair, 0.0) + (gross - pos.entry_cost - exit_cost)
            trades.append(
                {
                    "pair": pair,
                    "entry_date": pos.entry_date,
                    "exit_date": date,
                    "direction": pos.direction,
                    "gross_pnl": gross,
                    "costs": pos.entry_cost + exit_cost,
                    "net_pnl": gross - pos.entry_cost - exit_cost,
                    "notional": pos.notional,
                    "regime_filter_reason": getattr(pos, "regime_filter_reason", "allowed"),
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
                    pos.regime_filter_reason = entry.get("regime_filter_reason")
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
                    regime_reason = None
                    if config.regime_gate is not None and config.regime_features is not None:
                        if sig_date in config.regime_features.index:
                            feat = config.regime_features.loc[sig_date]
                        else:
                            feat = config.regime_features.iloc[-1]
                        allowed, regime_reason = config.regime_gate.is_entry_allowed(sig_date, feat)
                        if not allowed:
                            continue

                    n_active = max(config.max_active_pairs, 1)
                    spread_s = None
                    if pair_spreads and pair in pair_spreads:
                        spread_s = pair_spreads[pair]
                    elif spread_returns and pair in spread_returns:
                        spread_s = spread_returns[pair].cumsum()

                    if spread_s is not None and sig_date in spread_s.index:
                        notional = compute_pair_notional(
                            capital_inr=config.initial_capital,
                            n_pairs=n_active,
                            spread=spread_s,
                            as_of=sig_date,
                            method=config.sizing_method,
                            target_annual_vol=config.target_annual_vol,
                            leverage=config.leverage,
                            min_notional_frac=config.min_notional_frac,
                            max_notional_frac=config.max_notional_frac,
                        )
                    else:
                        notional = config.initial_capital * config.leverage / n_active
                    pending_entries.append(
                        {
                            "pair": pair,
                            "direction": int(row["position"]),
                            "y_sym": y_sym,
                            "x_sym": x_sym,
                            "beta": beta,
                            "notional": notional,
                            "regime_filter_reason": regime_reason or "allowed",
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
