"""Spread-based pairs backtest (cleaner PnL for stat-arb).

Convention used in this module:
  - `notional` is the per-pair y-leg INR exposure (the x-leg is implicitly
    sized so that β·x matches y on a log-spread basis, giving a market-neutral
    long/short position).
  - Δspread on log-prices ≈ Δy/y − β·Δx/x → multiplying by y-leg notional
    gives a first-order INR P&L. This matches standard pairs-research convention
    and keeps the engine independent of share-rounding artifacts.
"""

from __future__ import annotations

import pandas as pd

from pairs_trading.backtest.engine import (
    BacktestConfig,
    BacktestResult,
    _pair_entry_cost,
    _roll_cost_for_date,
)
from pairs_trading.execution.costs import compute_round_trip_cost
from pairs_trading.portfolio.risk import portfolio_drawdown_kill
from pairs_trading.portfolio.sizing import compute_pair_notional


def _pair_key(pair: tuple[str, str]) -> str:
    return f"{pair[0]}|{pair[1]}"


def _leg_cost(notional: float, config: BacktestConfig, half_trip: bool = True) -> float:
    """Transaction cost for one pair entry or exit (both legs)."""
    if config.use_fo_costs:
        return _pair_entry_cost(notional, config, "", "", half_trip=half_trip)
    multiplier = max(config.pair_legs, 1)
    base = compute_round_trip_cost(notional, config.cost_model) / (1 if not half_trip else 2)
    return base * multiplier


def run_spread_backtest(
    pair_signals: dict[tuple[str, str], pd.DataFrame],
    pair_spreads: dict[tuple[str, str], pd.Series],
    config: BacktestConfig,
) -> BacktestResult:
    """
    PnL = position_{t-1} × Δspread_t × scale_t.
    Standard mean-reversion spread backtest used in pairs research.
    """
    all_dates = sorted(set().union(*[s.index for s in pair_spreads.values()]))
    dates = pd.DatetimeIndex(all_dates)

    cash = config.initial_capital
    equity_hist: list[float] = []
    trades: list[dict] = []
    position_rows: list[dict] = []
    pair_pnl: dict[tuple[str, str], float] = {p: 0.0 for p in pair_signals}
    filtered_signals: list[dict] = []

    open_pos: dict[tuple, dict] = {}
    pending_entry: list[dict] = []
    pending_exit: list[tuple] = []

    for i, date in enumerate(dates):
        eq_so_far = pd.Series(equity_hist, index=dates[:i]) if i else pd.Series(dtype=float)
        halted = portfolio_drawdown_kill(eq_so_far, config.max_drawdown_kill) if i > 20 else False

        for pair in list(pending_exit):
            if pair not in open_pos:
                continue
            pos = open_pos.pop(pair)
            spread = pair_spreads[pair]
            if date not in spread.index:
                continue
            sp = float(spread.loc[date])
            d_sp = sp - pos["entry_spread"]
            gross = pos["direction"] * d_sp * pos["notional"]
            y_sym, x_sym = pair[0], pair[1]
            exit_cost = (
                _pair_entry_cost(pos["notional"], config, y_sym, x_sym, half_trip=True)
                if config.use_fo_costs
                else _leg_cost(pos["notional"], config, half_trip=True)
            )
            exit_cost += _roll_cost_for_date(date, config, y_sym, x_sym)
            net = gross - pos["entry_cost"] - exit_cost
            cash += gross - exit_cost
            pair_pnl[pair] += net
            trades.append(
                {
                    "pair": _pair_key(pair),
                    "pair_tuple": pair,
                    "entry_date": pos["entry_date"],
                    "exit_date": date,
                    "direction": pos["direction"],
                    "gross_pnl": gross,
                    "costs": pos["entry_cost"] + exit_cost,
                    "net_pnl": net,
                    "notional": pos["notional"],
                    "regime_filter_reason": pos.get("regime_filter_reason", "allowed"),
                }
            )
        pending_exit.clear()

        if not halted:
            for ent in pending_entry:
                pair = ent["pair"]
                if pair in open_pos or len(open_pos) >= config.max_active_pairs:
                    continue
                spread = pair_spreads[pair]
                if date not in spread.index:
                    continue
                y_sym, x_sym = pair[0], pair[1]
                entry_cost = (
                    _pair_entry_cost(ent["notional"], config, y_sym, x_sym, half_trip=True)
                    if config.use_fo_costs
                    else _leg_cost(ent["notional"], config, half_trip=True)
                )
                entry_cost += _roll_cost_for_date(date, config, y_sym, x_sym)
                cash -= entry_cost
                open_pos[pair] = {
                    "direction": ent["direction"],
                    "notional": ent["notional"],
                    "entry_date": date,
                    "entry_spread": float(spread.loc[date]),
                    "entry_cost": entry_cost,
                    "regime_filter_reason": ent.get("regime_filter_reason", "allowed"),
                }
        pending_entry.clear()

        sig_idx = i if config.use_lookahead else i - config.execution_lag
        if sig_idx >= 0:
            sig_date = dates[sig_idx]
            for pair, sig_df in pair_signals.items():
                if sig_date not in sig_df.index:
                    continue
                row = sig_df.loc[sig_date]
                if pair in open_pos:
                    if row.get("exit_signal") or row.get("stop_signal"):
                        pos = open_pos[pair]
                        held = (sig_date - pos["entry_date"]).days
                        if row.get("stop_signal") or held >= config.min_holding_days:
                            if pair not in pending_exit:
                                pending_exit.append(pair)
                elif not halted and row.get("entry_signal"):
                    regime_reason = row.get("regime_filter_reason", "allowed")
                    if config.regime_gate is not None and config.regime_features is not None:
                        if sig_date in config.regime_features.index:
                            feat = config.regime_features.loc[sig_date]
                        else:
                            feat = config.regime_features.iloc[-1]
                        allowed, regime_reason = config.regime_gate.is_entry_allowed(sig_date, feat)
                        if not allowed:
                            filtered_signals.append(
                                {
                                    "date": sig_date,
                                    "pair": _pair_key(pair),
                                    "regime_filter_reason": regime_reason,
                                }
                            )
                            continue

                    spread = pair_spreads[pair]
                    notional = compute_pair_notional(
                        config.initial_capital,
                        config.max_active_pairs,
                        spread,
                        sig_date,
                        method=config.sizing_method,
                        target_annual_vol=config.target_annual_vol,
                        min_notional_frac=config.min_notional_frac,
                        max_notional_frac=config.max_notional_frac,
                    )
                    pending_entry.append(
                        {
                            "pair": pair,
                            "direction": int(row["position"]),
                            "notional": notional,
                            "regime_filter_reason": regime_reason,
                        }
                    )

        mtm = 0.0
        for pair, pos in open_pos.items():
            spread = pair_spreads[pair]
            if date not in spread.index:
                continue
            d_sp = float(spread.loc[date]) - pos["entry_spread"]
            pair_mtm = pos["direction"] * d_sp * pos["notional"]
            mtm += pair_mtm
            position_rows.append(
                {
                    "date": date,
                    "pair": _pair_key(pair),
                    "direction": pos["direction"],
                    "mtm_pnl": pair_mtm,
                }
            )

        equity_hist.append(cash + mtm)

    equity_series = pd.Series(equity_hist, index=dates, name="equity")
    returns = equity_series.pct_change().fillna(0.0)
    return BacktestResult(
        equity_curve=equity_series,
        returns=returns,
        trades=pd.DataFrame(trades),
        positions=pd.DataFrame(position_rows),
        pair_attribution=pd.DataFrame(
            [{"pair": _pair_key(p), "net_pnl": v} for p, v in pair_pnl.items()]
        ),
        metadata={
            "initial_capital": config.initial_capital,
            "final_equity": float(equity_series.iloc[-1]),
            "total_costs": float(pd.DataFrame(trades)["costs"].sum()) if trades else 0.0,
            "n_trades": len(trades),
            "mode": "spread_pnl",
            "regime_filtered_signals": filtered_signals,
        },
    )
