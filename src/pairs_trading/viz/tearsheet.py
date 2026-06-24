"""Publication-quality backtest tearsheets."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd

from pairs_trading.analytics.attribution import pair_attribution_summary
from pairs_trading.analytics.metrics import (
    calmar_ratio,
    max_drawdown,
    sharpe_ratio,
    sortino_ratio,
)
from pairs_trading.backtest.engine import BacktestResult


def generate_tearsheet(
    result: BacktestResult,
    benchmark: pd.Series,
    output_path: Path,
    title: str = "NSE Banking StatArb",
    rf: pd.Series | None = None,
    is_oos_split: pd.Timestamp | None = None,
) -> None:
    """
    Multi-panel figure with equity curve, drawdown, attribution, and metrics.
    Saves PNG; also writes companion HTML if plotly available.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    equity = result.equity_curve
    returns = result.returns
    rf_series = rf if rf is not None else pd.Series(0.0, index=returns.index)
    bench = benchmark.reindex(returns.index).ffill().pct_change().fillna(0)
    bench_equity = (1 + bench).cumprod() * equity.iloc[0]

    max_dd, peak, trough = max_drawdown(equity)
    metrics = {
        "Sharpe": sharpe_ratio(returns, rf_series),
        "Sortino": sortino_ratio(returns, rf_series),
        "Calmar": calmar_ratio(returns),
        "Max DD": max_dd,
        "Win %": (
            float((result.trades["net_pnl"] > 0).mean())
            if not result.trades.empty
            else 0.0
        ),
        "Trades": result.metadata.get("n_trades", 0),
        "Total Costs": result.metadata.get("total_costs", 0),
    }

    fig = plt.figure(figsize=(16, 12))
    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.35, wspace=0.25)

    # 1. Equity curve
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(equity.index, equity.values, label="Strategy", linewidth=1.5)
    ax1.plot(bench_equity.index, bench_equity.values, label="Bank Nifty (scaled)", alpha=0.7)
    if is_oos_split is not None and is_oos_split in equity.index:
        ax1.axvline(is_oos_split, color="gray", linestyle="--", alpha=0.8, label="OOS start")
        ax1.axvspan(equity.index[0], is_oos_split, alpha=0.05, color="blue")
        ax1.axvspan(is_oos_split, equity.index[-1], alpha=0.05, color="green")
    ax1.set_yscale("log")
    ax1.set_title(title)
    ax1.legend(loc="upper left")
    ax1.set_ylabel("Equity (INR, log)")

    # 2. Drawdown
    ax2 = fig.add_subplot(gs[1, 0])
    running_max = equity.cummax()
    dd = (equity - running_max) / running_max
    ax2.fill_between(dd.index, dd.values, 0, color="salmon", alpha=0.7)
    ax2.set_title("Drawdown")
    ax2.set_ylabel("DD")

    # 3. Rolling Sharpe
    ax3 = fig.add_subplot(gs[1, 1])
    roll = returns.rolling(126).apply(
        lambda s: s.mean() / s.std() * np.sqrt(252) if s.std() > 0 else 0, raw=False
    )
    ax3.plot(roll.index, roll.values)
    ax3.axhline(0, color="black", linewidth=0.5)
    ax3.set_title("Rolling 6M Sharpe")

    # 4. Pair attribution
    ax4 = fig.add_subplot(gs[2, 0])
    attr = pair_attribution_summary(result)
    if not attr.empty:
        label_col = "pair_key" if "pair_key" in attr.columns else "pair"
        labels = attr[label_col].astype(str).str[:20]
        ax4.barh(labels, attr["net_pnl"])
        ax4.set_title("P&L by Pair")
        ax4.set_xlabel("Net P&L (INR)")

    # 5. Trade return distribution
    ax5 = fig.add_subplot(gs[2, 1])
    if not result.trades.empty:
        ax5.hist(result.trades["net_pnl"], bins=20, edgecolor="black", alpha=0.7)
        ax5.set_title("Trade P&L Distribution")
        ax5.set_xlabel("Net P&L (INR)")

    # Metrics table
    metric_text = "\n".join(f"{k}: {v:.3f}" if isinstance(v, float) else f"{k}: {v}" for k, v in metrics.items())
    fig.text(0.02, 0.02, metric_text, fontsize=9, family="monospace", verticalalignment="bottom")

    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    html_path = output_path.with_suffix(".html")
    _write_html_report(result, equity, bench_equity, metrics, html_path, title)


def _write_html_report(
    result: BacktestResult,
    equity: pd.Series,
    benchmark: pd.Series,
    metrics: dict,
    path: Path,
    title: str,
) -> None:
    rows = "".join(f"<tr><td>{k}</td><td>{v:.4f}</td></tr>" if isinstance(v, float) else f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in metrics.items())
    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>{title}</title>
<style>body{{font-family:sans-serif;margin:2em}}table{{border-collapse:collapse}}td,th{{border:1px solid #ccc;padding:6px 12px}}</style>
</head><body>
<h1>{title}</h1>
<h2>Summary Metrics</h2>
<table><tr><th>Metric</th><th>Value</th></tr>{rows}</table>
<p>Final equity: {equity.iloc[-1]:,.0f} INR | Trades: {len(result.trades)}</p>
</body></html>"""
    path.write_text(html)
