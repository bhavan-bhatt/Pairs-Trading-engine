"""P&L attribution: regime-conditional performance, cost bridge, structural breaks."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from pairs_trading.analytics.metrics import sharpe_ratio
from pairs_trading.backtest.engine import BacktestResult
from pairs_trading.execution.costs import (
    IndianEquityCosts,
    IndianFOCosts,
    compute_fo_round_trip_cost,
    compute_round_trip_cost,
    cost_in_bps,
)
from pairs_trading.stats.cointegration import compute_spread_ic


def pair_attribution_summary(result: BacktestResult) -> pd.DataFrame:
    """Aggregate trade-level P&L by pair."""
    if result.trades.empty:
        return result.pair_attribution
    trades = result.trades.copy()
    trades["pair_key"] = trades["pair"].apply(
        lambda p: f"{p[0]}|{p[1]}" if isinstance(p, (tuple, list)) else str(p)
    )
    return (
        trades.groupby("pair_key")
        .agg(
            net_pnl=("net_pnl", "sum"),
            n_trades=("net_pnl", "count"),
            win_rate=("net_pnl", lambda s: (s > 0).mean()),
            avg_pnl=("net_pnl", "mean"),
        )
        .reset_index()
        .sort_values("net_pnl", ascending=False)
    )


def regime_conditional_sharpe(
    returns: pd.Series,
    regime_series: pd.Series,
    rf: pd.Series,
    state_labels: Optional[dict[int, str]] = None,
) -> pd.DataFrame:
    """
    Sharpe ratio conditional on each HMM regime state.

    Returns one row per state: state, label, n_days, n_active_days, sharpe,
    hit_rate, avg_return, avg_holding.
    """
    aligned = pd.concat(
        [returns.rename("ret"), regime_series.rename("state"), rf.rename("rf")],
        axis=1,
    ).dropna()
    if aligned.empty:
        return pd.DataFrame(
            columns=[
                "state",
                "label",
                "n_days",
                "n_active_days",
                "sharpe",
                "hit_rate",
                "avg_return",
                "avg_holding",
            ]
        )

    default_labels = {0: "mean_reverting", 1: "transitioning", 2: "trending_crisis"}
    labels = state_labels or default_labels
    rows = []

    for state in sorted(aligned["state"].unique()):
        mask = aligned["state"] == state
        sub = aligned.loc[mask]
        sub_ret = sub["ret"]
        sub_rf = sub["rf"]
        active = sub_ret.abs() > 1e-8
        sr = sharpe_ratio(sub_ret, sub_rf)
        rows.append(
            {
                "state": int(state),
                "label": labels.get(int(state), f"state_{int(state)}"),
                "n_days": int(len(sub)),
                "n_active_days": int(active.sum()),
                "sharpe": float(sr),
                "hit_rate": float((sub_ret > 0).mean()),
                "avg_return": float(sub_ret.mean()),
                "avg_holding": float("nan"),
            }
        )

    return pd.DataFrame(rows)


def cost_bridge_attribution(
    trades: pd.DataFrame,
    fo_costs: IndianFOCosts | None = None,
    cash_costs: IndianEquityCosts | None = None,
    returns: pd.Series | None = None,
    rf: pd.Series | None = None,
) -> pd.DataFrame:
    """
    Compare strategy P&L under cash delivery vs F&O cost regimes.

    Returns summary rows for waterfall chart: gross, cash costs, F&O costs,
    net under each regime, and aggregate Sharpes.
    """
    fo_costs = fo_costs or IndianFOCosts()
    cash_costs = cash_costs or IndianEquityCosts.zerodha_delivery()

    if trades.empty:
        return pd.DataFrame(
            {
                "metric": [
                    "Gross P&L",
                    "Cash delivery cost",
                    "F&O cost",
                    "Cash net P&L",
                    "F&O net P&L",
                    "Cost saving (F&O vs cash)",
                    "Gross Sharpe",
                    "Net Sharpe (cash)",
                    "Net Sharpe (F&O)",
                ],
                "value_inr": [0.0] * 9,
                "value_bps": [0.0] * 9,
            }
        )

    t = trades.copy()
    if "gross_pnl" not in t.columns:
        t["gross_pnl"] = t.get("net_pnl", 0) + t.get("costs", 0)

    gross_total = float(t["gross_pnl"].sum())
    actual_cost = float(t.get("costs", pd.Series(0.0, index=t.index)).sum())
    fo_net = float(t["net_pnl"].sum()) if "net_pnl" in t.columns else gross_total - actual_cost

    cash_cost_total = 0.0
    fo_cost_total = 0.0
    for _, row in t.iterrows():
        notional = float(row.get("notional", 100_000))
        cash_cost_total += compute_round_trip_cost(notional, cash_costs)
        fo_cost_total += compute_fo_round_trip_cost(notional, 50, 1, fo_costs)["total"]

    cash_net = gross_total - cash_cost_total
    saving = cash_cost_total - fo_cost_total

    avg_notional = float(t["notional"].mean()) if "notional" in t.columns else 100_000.0
    gross_bps = cost_in_bps(avg_notional, gross_total / max(len(t), 1))
    cash_bps = cost_in_bps(avg_notional, cash_cost_total / max(len(t), 1))
    fo_bps = cost_in_bps(avg_notional, fo_cost_total / max(len(t), 1))

    gross_sr = net_sr_cash = net_sr_fo = float("nan")
    if returns is not None and len(returns.dropna()) > 20:
        rf_s = rf if rf is not None else pd.Series(0.0, index=returns.index)
        gross_sr = sharpe_ratio(returns, rf_s)
        scale = fo_net / gross_total if gross_total != 0 else 1.0
        net_sr_fo = gross_sr * scale
        net_sr_cash = gross_sr * (cash_net / gross_total) if gross_total != 0 else gross_sr

    rows = [
        ("Gross P&L", gross_total, gross_bps),
        ("Cash delivery cost", -cash_cost_total, -cash_bps),
        ("F&O cost", -fo_cost_total, -fo_bps),
        ("Cash net P&L", cash_net, cost_in_bps(avg_notional, cash_net / max(len(t), 1))),
        ("F&O net P&L", fo_net, cost_in_bps(avg_notional, fo_net / max(len(t), 1))),
        ("Cost saving (F&O vs cash)", saving, cash_bps - fo_bps),
        ("Gross Sharpe", gross_sr, float("nan")),
        ("Net Sharpe (cash)", net_sr_cash, float("nan")),
        ("Net Sharpe (F&O)", net_sr_fo, float("nan")),
    ]

    return pd.DataFrame(
        {"metric": [r[0] for r in rows], "value_inr": [r[1] for r in rows], "value_bps": [r[2] for r in rows]}
    )


def _detect_break_dates(
    probs: pd.Series,
    threshold: float = 0.50,
    min_gap_days: int = 20,
    max_breaks: int = 15,
) -> pd.Series:
    """Upward threshold crossings, deduplicated to significant break dates only."""
    p = probs.sort_index().astype(float)
    if p.empty:
        return pd.Series(dtype=float)

    above = p >= threshold
    cross = above & ~above.shift(1, fill_value=False)
    candidates = p[cross]
    if candidates.empty:
        candidates = p.nlargest(min(5, len(p)))

    selected: list[tuple[pd.Timestamp, float]] = []
    for dt, val in candidates.sort_values(ascending=False).items():
        if any(abs((dt - s[0]).days) < min_gap_days for s in selected):
            continue
        selected.append((pd.Timestamp(dt), float(val)))
        if len(selected) >= max_breaks:
            break

    if not selected:
        return pd.Series(dtype=float)
    out = pd.Series({dt: val for dt, val in selected}).sort_index()
    return out


def _trading_day_lag(index: pd.DatetimeIndex, dt: pd.Timestamp, event_date: pd.Timestamp) -> int:
    """Signed trading-day distance between `dt` and `event_date`."""
    dt, event_date = pd.Timestamp(dt), pd.Timestamp(event_date)
    i_dt = index.searchsorted(dt, side="left")
    i_ev = index.searchsorted(event_date, side="left")
    i_dt = min(i_dt, len(index) - 1)
    i_ev = min(i_ev, len(index) - 1)
    return int(i_dt - i_ev)


def structural_break_chronology(
    bocpd_probs: pd.Series,
    prices: pd.Series,
    known_events: list[dict],
    threshold: float = 0.50,
) -> pd.DataFrame:
    """
    Map BOCPD break detections to known market events (±10 trading days).

    known_events: [{"date": "2023-07-01", "name": "HDFC-HDFCBANK merger"}, ...]
    """
    if bocpd_probs.empty:
        return pd.DataFrame(
            columns=[
                "break_date",
                "bocpd_prob",
                "aligned_event",
                "days_lag",
                "price_impact_5d_pct",
            ]
        )

    probs = bocpd_probs.sort_index()
    breaks = _detect_break_dates(probs, threshold=threshold)

    px = prices.sort_index().astype(float)
    px_index = pd.DatetimeIndex(px.index)
    events = [
        {"date": pd.Timestamp(e["date"]), "name": e["name"]}
        for e in known_events
    ]

    rows = []
    for dt, prob in breaks.items():
        aligned_name = None
        days_lag = None
        for ev in events:
            trading_lag = _trading_day_lag(px_index, dt, ev["date"])
            if abs(trading_lag) <= 10:
                aligned_name = ev["name"]
                days_lag = trading_lag
                break

        impact = float("nan")
        if dt in px.index:
            loc = px.index.get_loc(dt)
            if isinstance(loc, slice):
                loc = loc.start
            if loc + 5 < len(px):
                impact = float(px.iloc[loc + 5] / px.iloc[loc] - 1)

        rows.append(
            {
                "break_date": pd.Timestamp(dt),
                "bocpd_prob": float(prob),
                "aligned_event": aligned_name,
                "days_lag": days_lag,
                "price_impact_5d_pct": impact,
            }
        )

    return pd.DataFrame(rows)


def pair_ic_over_time(
    spread: pd.Series,
    forward_days: int = 5,
    rolling_window: int = 252,
) -> pd.Series:
    """Rolling Information Coefficient of spread mean-reversion predictability."""
    clean = spread.dropna().astype(float)
    if len(clean) < rolling_window + forward_days:
        return pd.Series(dtype=float)

    ic_values: list[float] = []
    ic_index: list[pd.Timestamp] = []

    for end in range(rolling_window, len(clean)):
        window = clean.iloc[end - rolling_window : end]
        ic = compute_spread_ic(window, forward_days=forward_days)
        ic_values.append(ic)
        ic_index.append(clean.index[end - 1])

    return pd.Series(ic_values, index=ic_index, name="rolling_ic")


def regime_ic_comparison(
    spread: pd.Series,
    regime_series: pd.Series,
    mean_reverting_state: int = 0,
    forward_days: int = 5,
) -> pd.DataFrame:
    """
    Compare unconditional vs regime-conditional IC for tearsheet panel 9.

    Returns DataFrame with columns: ic_unconditional, ic_regime_conditional.
    """
    ic_uncond = compute_spread_ic(spread, forward_days=forward_days)

    aligned = pd.concat([spread, regime_series], axis=1).dropna()
    if aligned.empty:
        return pd.DataFrame({"ic_unconditional": [ic_uncond], "ic_regime_conditional": [float("nan")]})

    aligned.columns = ["spread", "state"]
    mr_spread = aligned.loc[aligned["state"] == mean_reverting_state, "spread"]
    ic_mr = compute_spread_ic(mr_spread, forward_days=forward_days) if len(mr_spread) > 50 else float("nan")

    return pd.DataFrame(
        {
            "ic_unconditional": [ic_uncond],
            "ic_regime_conditional": [ic_mr],
        }
    )
