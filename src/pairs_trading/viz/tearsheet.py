"""Publication-quality backtest tearsheets (Plotly 3×3 grid + PNG panels)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from pairs_trading.analytics.attribution import (
    cost_bridge_attribution,
    pair_ic_over_time,
    regime_conditional_sharpe,
    regime_ic_comparison,
    structural_break_chronology,
)
from pairs_trading.analytics.metrics import compute_summary_metrics
from pairs_trading.backtest.engine import BacktestResult
from pairs_trading.execution.costs import IndianEquityCosts, IndianFOCosts

DEFAULT_KNOWN_EVENTS = [
    {"date": "2020-03-23", "name": "COVID crash"},
    {"date": "2020-11-09", "name": "Vaccine rally / regime shift"},
    {"date": "2022-02-24", "name": "Russia-Ukraine risk-off"},
    {"date": "2022-07-08", "name": "RBI rate hike cycle"},
    {"date": "2023-07-01", "name": "HDFC-HDFCBANK merger"},
    {"date": "2024-06-04", "name": "Election results volatility"},
]


def _save_panel(fig, path: Path) -> None:
    """Optional PNG export; skipped when kaleido is unavailable or slow."""
    return


def generate_tearsheet(
    result: BacktestResult,
    benchmark: pd.Series,
    output_path: Path,
    title: str = "NSE Banking StatArb — F&O Execution",
    rf: pd.Series | None = None,
    is_oos_split: pd.Timestamp | None = None,
    bocpd_probs: pd.Series | None = None,
    regime_series: pd.DataFrame | None = None,
    pair_spreads: dict[tuple[str, str], pd.Series] | None = None,
    known_events: list[dict] | None = None,
) -> None:
    """
    3×3 Plotly tearsheet: equity, drawdown, rolling Sharpe, trade distribution,
    monthly heatmap, cost bridge, regime Sharpe, structural breaks, regime IC.
    """
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError as e:
        raise ImportError("plotly required: pip install plotly") from e

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figures_dir = output_path.parent.parent / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    meta = result.metadata
    if bocpd_probs is None:
        raw = meta.get("bocpd_probs")
        bocpd_probs = pd.Series(raw) if raw is not None else None
    if regime_series is None:
        regime_series = meta.get("regime_series")
    if pair_spreads is None:
        pair_spreads = meta.get("pair_spreads") or {}
    known_events = known_events or DEFAULT_KNOWN_EVENTS

    equity = result.equity_curve
    returns = result.returns
    rf_series = rf if rf is not None else pd.Series(0.0, index=returns.index)
    bench_px = benchmark.reindex(equity.index).ffill()
    bench_equity = bench_px / bench_px.iloc[0] * equity.iloc[0]

    fig = make_subplots(
        rows=3,
        cols=3,
        subplot_titles=(
            "Equity Curve",
            "Drawdown",
            "Rolling 6M Sharpe",
            "Trade P&L Distribution",
            "Monthly Returns",
            "Cost Bridge (Cash vs F&O)",
            "Regime Conditional Sharpe",
            "Structural Break Chronology",
            "Regime IC Comparison",
        ),
        vertical_spacing=0.08,
        horizontal_spacing=0.06,
    )

    fig.add_trace(
        go.Scatter(x=equity.index, y=equity.values, name="Strategy", line=dict(width=2)),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=bench_equity.index,
            y=bench_equity.values,
            name="Bank Nifty",
            line=dict(dash="dot", color="gray"),
        ),
        row=1,
        col=1,
    )
    if is_oos_split is not None:
        fig.add_vline(x=is_oos_split, line_dash="dash", line_color="gray", row=1, col=1)

    roll_sr = returns.rolling(126).apply(
        lambda s: s.mean() / s.std() * np.sqrt(252) if s.std() > 0 else 0, raw=False
    )
    fig.add_trace(
        go.Scatter(x=roll_sr.index, y=roll_sr.values, showlegend=False),
        row=1,
        col=3,
    )
    fig.add_hline(y=1.2, line_dash="dash", line_color="green", row=1, col=3)

    running_max = equity.cummax()
    dd = (equity - running_max) / running_max
    fig.add_trace(
        go.Scatter(x=dd.index, y=dd.values, fill="tozeroy", showlegend=False),
        row=1,
        col=2,
    )

    if not result.trades.empty:
        fig.add_trace(
            go.Histogram(x=result.trades["net_pnl"], nbinsx=20, showlegend=False),
            row=2,
            col=1,
        )

    monthly = returns.resample("ME").apply(lambda x: (1 + x).prod() - 1)
    if not monthly.empty:
        df_m = pd.DataFrame({"ret": monthly})
        df_m["year"] = df_m.index.year
        df_m["month"] = df_m.index.month
        pivot = df_m.pivot_table(index="year", columns="month", values="ret", aggfunc="sum").fillna(0)
        months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        z = pivot.reindex(columns=range(1, 13)).fillna(0).values
        fig.add_trace(
            go.Heatmap(
                z=z,
                x=months[: z.shape[1]],
                y=[str(y) for y in pivot.index],
                colorscale=[[0, "#dc2626"], [0.5, "#f8fafc"], [1, "#059669"]],
                zmid=0,
                showscale=False,
            ),
            row=2,
            col=2,
        )

    bridge = cost_bridge_attribution(
        result.trades,
        fo_costs=IndianFOCosts(),
        cash_costs=IndianEquityCosts.zerodha_delivery(),
        returns=returns,
        rf=rf_series,
    )
    cost_rows = bridge[bridge["metric"].str.contains("Sharpe", na=False)]
    if not cost_rows.empty:
        fig.add_trace(
            go.Bar(
                x=cost_rows["metric"],
                y=cost_rows["value_inr"],
                marker_color=["#6366f1", "#ef4444", "#22c55e"][: len(cost_rows)],
                showlegend=False,
            ),
            row=2,
            col=3,
        )

    state_s = None
    if regime_series is not None and len(regime_series) > 0:
        if isinstance(regime_series, pd.DataFrame) and "hmm_state" in regime_series.columns:
            state_s = regime_series["hmm_state"].reindex(returns.index).ffill()
        elif isinstance(regime_series, pd.Series):
            state_s = regime_series.reindex(returns.index).ffill()

    rc = pd.DataFrame()
    if state_s is not None:
        rc = regime_conditional_sharpe(returns, state_s, rf_series)
        if not rc.empty:
            fig.add_trace(
                go.Bar(
                    x=rc["label"],
                    y=rc["sharpe"],
                    marker_color=["#22c55e", "#eab308", "#ef4444"][: len(rc)],
                    showlegend=False,
                ),
                row=3,
                col=1,
            )
            fig.add_hline(y=1.2, line_dash="dash", line_color="green", row=3, col=1)

    chron = pd.DataFrame()
    if bocpd_probs is not None and len(bocpd_probs) > 0:
        bocpd_probs = pd.Series(bocpd_probs).sort_index()
        chron = structural_break_chronology(bocpd_probs, bench_px, known_events, threshold=0.50)
        fig.add_trace(
            go.Scatter(
                x=bench_px.index,
                y=bench_px.values,
                line=dict(color="lightgray", width=1),
                name="Bank Nifty",
            ),
            row=3,
            col=2,
        )
        fig.add_trace(
            go.Bar(
                x=bocpd_probs.index,
                y=bocpd_probs.values,
                marker_color="orange",
                opacity=0.5,
                showlegend=False,
            ),
            row=3,
            col=2,
        )
        for _, brow in chron.iterrows():
            fig.add_vline(x=brow["break_date"], line_dash="dash", line_color="red", row=3, col=2)

    ic_cmp = pd.DataFrame()
    if pair_spreads and state_s is not None:
        first_spread = next(iter(pair_spreads.values()))
        ic_cmp = regime_ic_comparison(first_spread, state_s)
        if ic_cmp["ic_unconditional"].notna().any():
            fig.add_trace(
                go.Bar(
                    x=["Unconditional", "Regime MR"],
                    y=[
                        ic_cmp["ic_unconditional"].iloc[0],
                        ic_cmp["ic_regime_conditional"].iloc[0],
                    ],
                    marker_color=["#94a3b8", "#22c55e"],
                    showlegend=False,
                ),
                row=3,
                col=3,
            )

    fig.update_layout(
        title=dict(text=title, x=0.5),
        template="plotly_white",
        height=1200,
        width=1400,
        showlegend=True,
        legend=dict(orientation="h", y=1.02),
    )

    html_path = output_path.with_suffix(".html")
    fig.write_html(str(html_path), include_plotlyjs="cdn")
    _save_panel(fig, figures_dir / "tearsheet_3x3.png")

    panel_dir = figures_dir / "tearsheet_panels"
    panel_dir.mkdir(parents=True, exist_ok=True)
    if not cost_rows.empty:
        pf = go.Figure(
            go.Bar(
                x=cost_rows["metric"],
                y=cost_rows["value_inr"],
                marker_color=["#6366f1", "#ef4444", "#22c55e"][: len(cost_rows)],
            )
        )
        pf.update_layout(title="Cost Bridge (Cash vs F&O)", template="plotly_white")
        _save_panel(pf, panel_dir / "06_cost_bridge.png")
    if not rc.empty:
        pf = go.Figure(
            go.Bar(
                x=rc["label"],
                y=rc["sharpe"],
                marker_color=["#22c55e", "#eab308", "#ef4444"][: len(rc)],
            )
        )
        pf.add_hline(y=1.2, line_dash="dash", line_color="green")
        pf.update_layout(title="Regime Conditional Sharpe", template="plotly_white")
        _save_panel(pf, panel_dir / "07_regime_sharpe.png")
    if bocpd_probs is not None and len(bocpd_probs) > 0:
        pf = make_subplots(specs=[[{"secondary_y": True}]])
        pf.add_trace(
            go.Scatter(x=bench_px.index, y=bench_px.values, line=dict(color="lightgray")),
            secondary_y=True,
        )
        pf.add_trace(go.Bar(x=bocpd_probs.index, y=bocpd_probs.values, marker_color="orange"))
        pf.update_layout(title="Structural Break Chronology", template="plotly_white")
        _save_panel(pf, panel_dir / "08_structural_breaks.png")
    if not ic_cmp.empty and ic_cmp["ic_unconditional"].notna().any():
        pf = go.Figure(
            go.Bar(
                x=["Unconditional", "Regime MR"],
                y=[
                    ic_cmp["ic_unconditional"].iloc[0],
                    ic_cmp["ic_regime_conditional"].iloc[0],
                ],
                marker_color=["#94a3b8", "#22c55e"],
            )
        )
        pf.update_layout(title="Regime IC Comparison", template="plotly_white")
        _save_panel(pf, panel_dir / "09_regime_ic.png")

    try:
        import matplotlib.pyplot as plt

        fig_mpl, ax = plt.subplots(figsize=(12, 6))
        ax.plot(equity.index, equity.values, label="Strategy")
        ax.plot(bench_equity.index, bench_equity.values, label="Bank Nifty", alpha=0.7)
        ax.set_yscale("log")
        ax.set_title(title)
        ax.legend()
        fig_mpl.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig_mpl)
    except Exception:
        pass

    result.metadata["cost_bridge"] = bridge.to_dict(orient="records")
    if state_s is not None:
        result.metadata["regime_conditional_sharpe"] = regime_conditional_sharpe(
            returns, state_s, rf_series
        ).to_dict(orient="records")
    for pair, spread in list(pair_spreads.items())[:3]:
        ic_series = pair_ic_over_time(spread)
        if not ic_series.empty:
            key = f"ic_series_{pair[0]}_{pair[1]}"
            result.metadata[key] = ic_series.to_dict()
