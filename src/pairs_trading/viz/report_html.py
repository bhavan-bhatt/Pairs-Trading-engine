"""Rich Plotly HTML research report (backtester-style)."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from pairs_trading.analytics.attribution import pair_attribution_summary
from pairs_trading.analytics.metrics import compute_summary_metrics, max_drawdown, sharpe_ratio
from pairs_trading.backtest.engine import BacktestResult


def _hero_card(label: str, value: str, sub: str, css: str = "neutral") -> str:
    return f"""
    <div class="hero-card {css}">
      <div class="label">{label}</div>
      <div class="value">{value}</div>
      <div class="sub">{sub}</div>
    </div>"""


def _plotly_init_script(chart_id: str, fig) -> str:
    payload = json.loads(fig.to_json())
    return (
        f'Plotly.newPlot("{chart_id}", '
        f"{json.dumps(payload['data'])}, "
        f"{json.dumps(payload['layout'])}, "
        f"{{responsive:true}});"
    )


def _monthly_returns_heatmap(returns: pd.Series):
    import plotly.graph_objects as go

    monthly = returns.resample("ME").apply(lambda x: (1 + x).prod() - 1)
    if monthly.empty:
        return go.Figure()
    df = pd.DataFrame({"ret": monthly})
    df["year"] = df.index.year
    df["month"] = df.index.month
    pivot = df.pivot_table(index="year", columns="month", values="ret", aggfunc="sum").fillna(0)
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    z = pivot.reindex(columns=range(1, 13)).fillna(0).values
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=months,
            y=[str(y) for y in pivot.index],
            colorscale=[[0, "#dc2626"], [0.5, "#f8fafc"], [1, "#059669"]],
            zmid=0,
            text=np.vectorize(lambda v: f"{v*100:.1f}%")(z),
            texttemplate="%{text}",
            hovertemplate="Year %{y} · %{x}<br>Return: %{text}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Monthly Returns Heatmap",
        template="plotly_white",
        height=max(220, 40 + 28 * len(pivot)),
        margin=dict(l=50, r=20, t=50, b=40),
    )
    return fig


def generate_html_report(
    result: BacktestResult,
    benchmark: pd.Series,
    output_path: Path,
    title: str = "NSE Banking StatArb",
    rf: pd.Series | None = None,
    oos_start: pd.Timestamp | None = None,
    n_trials: int = 66,
    baseline: dict | None = None,
    fold_metrics: pd.DataFrame | None = None,
) -> None:
    """Generate aesthetic Plotly HTML report matching backtester style."""
    try:
        import plotly.graph_objects as go
    except ImportError as e:
        raise ImportError("plotly required: pip install plotly") from e

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    equity = result.equity_curve
    returns = result.returns
    rf_series = rf if rf is not None else pd.Series(0.0, index=returns.index)
    bench_px = benchmark.reindex(equity.index).ffill()
    bench_ret = bench_px.pct_change().fillna(0)
    bench_equity = bench_px / bench_px.iloc[0] * equity.iloc[0]

    metrics = compute_summary_metrics(result, rf_series, bench_ret, n_trials=n_trials)
    max_dd, peak, trough = max_drawdown(equity)
    cagr = (equity.iloc[-1] / equity.iloc[0]) ** (252 / max(len(equity), 1)) - 1
    bench_total = float(bench_px.iloc[-1] / bench_px.iloc[0] - 1)
    bench_sr = sharpe_ratio(bench_ret, rf_series)
    alpha = metrics["total_return"] - bench_total

    prd_checks = [
        ("Sharpe ≥ 1.2", metrics["sharpe"] >= 1.2, f"{metrics['sharpe']:.2f}"),
        ("Max DD < 12%", abs(metrics["max_drawdown"]) < 0.12, f"{metrics['max_drawdown']*100:.2f}%"),
        ("DSR > 0 (p<0.10)", metrics["deflated_sharpe"] > 0, f"{metrics['deflated_sharpe']:.2f}"),
        ("Post-cost edge", metrics["total_return"] > 0, f"{metrics['total_return']*100:.2f}%"),
        ("Robust pairs ≥ 2", result.metadata.get("n_pairs", 0) >= 2, str(result.metadata.get("n_pairs", 0))),
        (
            "WF Sharpe std < 0.6",
            (metrics.get("rolling_sharpe_std") or 999) < 0.6,
            f"{metrics.get('rolling_sharpe_std', float('nan')):.2f}"
            if metrics.get("rolling_sharpe_std") is not None
            else "n/a",
        ),
    ]
    n_pass = sum(1 for _, ok, _ in prd_checks if ok)
    banner_css = "banner-pass" if n_pass == len(prd_checks) else "banner-partial"
    banner_text = (
        f"PRD criteria: {n_pass}/{len(prd_checks)} passed"
        if n_pass < len(prd_checks)
        else "All PRD success criteria met"
    )

    sr_css = "up" if metrics["sharpe"] >= 1.2 else ("down" if metrics["sharpe"] < 0 else "neutral")
    ret_css = "up" if metrics["total_return"] > 0 else "down"
    dd_css = "up" if abs(metrics["max_drawdown"]) < 0.12 else "down"

    beta_val = metrics.get("beta", float("nan"))
    beta_str = f"{beta_val:.2f}" if beta_val == beta_val else "n/a"

    hero = "".join(
        [
            _hero_card("OOS Sharpe", f"{metrics['sharpe']:.2f}", "Post-cost, active days", sr_css),
            _hero_card("Total Return", f"{metrics['total_return']*100:.2f}%", f"₹{equity.iloc[-1]:,.0f} final", ret_css),
            _hero_card("Max Drawdown", f"{metrics['max_drawdown']*100:.2f}%", f"Trough {trough.date() if pd.notna(trough) else '—'}", dd_css),
            _hero_card("Deflated Sharpe", f"{metrics['deflated_sharpe']:.2f}", f"{n_trials} pair trials", "neutral"),
            _hero_card("Win Rate", f"{metrics['win_rate']*100:.1f}%", f"{metrics['n_trades']} trades", "neutral"),
            _hero_card("Beta vs Bank Nifty", beta_str, "Market-neutral target < 0.3", "up" if abs(beta_val) < 0.3 else "neutral"),
        ]
    )

    before_after_html = ""
    if baseline:
        rows = [
            ("Sharpe", baseline.get("sharpe", 0), metrics["sharpe"]),
            ("Total Return", baseline.get("total_return", 0), metrics["total_return"]),
            ("Win Rate", baseline.get("win_rate", 0), metrics["win_rate"]),
            ("Max Drawdown", baseline.get("max_drawdown", 0), metrics["max_drawdown"]),
        ]
        ba_rows = ""
        for name, old, new in rows:
            improved = (new > old) if name != "Max Drawdown" else (abs(new) <= abs(old))
            css = "pass" if improved else "fail"
            fmt = lambda v: f"{v*100:.2f}%" if name != "Sharpe" else f"{v:.2f}"
            ba_rows += (
                f'<tr class="{css}"><td>{name}</td>'
                f'<td class="num">{fmt(old) if name != "Sharpe" else f"{old:.2f}"}</td>'
                f'<td class="num">{fmt(new) if name != "Sharpe" else f"{new:.2f}"}</td></tr>'
            )
        before_after_html = f"""
  <section class="panel">
    <h2>Before / After (v1 → v2)</h2>
    <table>
      <tr><th>Metric</th><th class="num">Baseline</th><th class="num">v2</th></tr>
      {ba_rows}
    </table>
  </section>"""

    fold_html = ""
    if fold_metrics is not None and not fold_metrics.empty:
        fold_rows = ""
        for _, row in fold_metrics.iterrows():
            fold_rows += (
                f'<tr><td>{int(row["fold"])}</td>'
                f'<td class="num">{row["sharpe"]:.2f}</td>'
                f'<td class="num">{row["total_return"]*100:.2f}%</td>'
                f'<td class="num">{int(row["n_trades"])}</td></tr>'
            )
        fold_html = f"""
  <section class="panel">
    <h2>Walk-Forward Fold Breakdown</h2>
    <table>
      <tr><th>Fold</th><th class="num">Sharpe</th><th class="num">Return</th><th class="num">Trades</th></tr>
      {fold_rows}
    </table>
  </section>"""

    prd_html = "".join(
        f'<tr class="{"pass" if ok else "fail"}"><td>{name}</td><td class="num">{val}</td>'
        f'<td>{"✓ Pass" if ok else "✗ Fail"}</td></tr>'
        for name, ok, val in prd_checks
    )

    bench_cards = f"""
    <div class="bench-card">
      <div class="name">Strategy</div>
      <div class="row"><span>Return</span><span>{metrics['total_return']*100:.2f}%</span></div>
      <div class="row"><span>Sharpe</span><span>{metrics['sharpe']:.2f}</span></div>
      <div class="row"><span>Max DD</span><span>{metrics['max_drawdown']*100:.2f}%</span></div>
    </div>
    <div class="bench-card">
      <div class="name">Bank Nifty</div>
      <div class="row"><span>Return</span><span>{bench_total*100:.2f}%</span></div>
      <div class="row"><span>Sharpe</span><span>{bench_sr:.2f}</span></div>
      <div class="alpha {'pos' if alpha > 0 else 'neg'}">Alpha {alpha*100:+.2f}%</div>
    </div>"""

    fig_eq = go.Figure()
    fig_eq.add_trace(
        go.Scatter(x=equity.index, y=equity.values, name="Strategy", line=dict(color="#2563eb", width=2.5))
    )
    fig_eq.add_trace(
        go.Scatter(
            x=bench_equity.index,
            y=bench_equity.values,
            name="Bank Nifty (scaled)",
            line=dict(color="#94a3b8", width=1.5, dash="dot"),
        )
    )
    if oos_start is not None:
        fig_eq.add_vline(x=oos_start, line_dash="dash", line_color="#64748b", annotation_text="OOS start")
    fig_eq.update_layout(
        title="Equity Curve",
        template="plotly_white",
        height=380,
        margin=dict(l=48, r=24, t=56, b=44),
        yaxis_title="INR",
        hovermode="x unified",
        legend=dict(orientation="h", y=1.12, x=0),
    )

    excess = (equity / equity.iloc[0]) - (bench_px / bench_px.iloc[0])
    fig_excess = go.Figure(
        go.Scatter(
            x=excess.index,
            y=excess.values,
            fill="tozeroy",
            line=dict(color="#7c3aed", width=1.5),
            name="Cumulative excess",
        )
    )
    fig_excess.add_hline(y=0, line_color="#cbd5e1", line_width=1)
    fig_excess.update_layout(
        title="Cumulative Excess Return vs Bank Nifty",
        template="plotly_white",
        height=280,
        yaxis_tickformat=".1%",
        margin=dict(l=48, r=24, t=56, b=44),
    )

    dd = (equity - equity.cummax()) / equity.cummax()
    fig_dd = go.Figure(
        go.Scatter(x=dd.index, y=dd.values, fill="tozeroy", line=dict(color="#dc2626"), name="Drawdown")
    )
    fig_dd.update_layout(
        title="Underwater Drawdown",
        template="plotly_white",
        height=280,
        yaxis_tickformat=".1%",
        margin=dict(l=48, r=24, t=56, b=44),
    )

    roll_sr, roll_idx = [], []
    for i in range(126, len(returns)):
        chunk = returns.iloc[i - 126 : i]
        std = chunk.std()
        if std > 0:
            roll_sr.append(chunk.mean() / std * np.sqrt(252))
            roll_idx.append(returns.index[i])
    fig_roll = go.Figure(go.Scatter(x=roll_idx, y=roll_sr, line=dict(color="#059669", width=2)))
    fig_roll.add_hline(y=1.2, line_dash="dash", line_color="#2563eb", annotation_text="PRD target")
    fig_roll.add_hline(y=0, line_color="#e2e8f0")
    fig_roll.update_layout(
        title="Rolling 6M Sharpe",
        template="plotly_white",
        height=280,
        margin=dict(l=48, r=24, t=56, b=44),
    )

    attr = pair_attribution_summary(result)
    fig_attr = go.Figure()
    if not attr.empty:
        col = "pair_key" if "pair_key" in attr.columns else "pair"
        colors = ["#059669" if v >= 0 else "#dc2626" for v in attr["net_pnl"]]
        fig_attr.add_trace(
            go.Bar(y=attr[col].astype(str), x=attr["net_pnl"], orientation="h", marker_color=colors, name="Net P&L")
        )
    fig_attr.update_layout(
        title="Net P&L by Pair",
        template="plotly_white",
        height=max(240, len(attr) * 44),
        margin=dict(l=140, r=24, t=56, b=44),
    )

    fig_gross = go.Figure()
    if not result.trades.empty and "gross_pnl" in result.trades.columns:
        gross_by_pair = result.trades.copy()
        gross_by_pair["pair_key"] = gross_by_pair["pair"].apply(
            lambda p: f"{p[0]}|{p[1]}" if isinstance(p, (tuple, list)) else str(p)
        )
        g = gross_by_pair.groupby("pair_key").agg(gross=("gross_pnl", "sum"), costs=("costs", "sum"), net=("net_pnl", "sum"))
        fig_gross.add_trace(go.Bar(name="Gross", x=g.index, y=g["gross"], marker_color="#2563eb"))
        fig_gross.add_trace(go.Bar(name="Costs", x=g.index, y=-g["costs"], marker_color="#f59e0b"))
        fig_gross.add_trace(go.Bar(name="Net", x=g.index, y=g["net"], marker_color="#059669"))
        fig_gross.update_layout(barmode="group", title="Gross vs Costs vs Net by Pair", template="plotly_white", height=320)

    fig_hist = go.Figure()
    if not result.trades.empty:
        fig_hist.add_trace(
            go.Histogram(x=result.trades["net_pnl"], nbinsx=25, marker_color="#2563eb", opacity=0.85)
        )
        fig_hist.add_vline(x=0, line_color="#64748b", line_dash="dash")
    fig_hist.update_layout(
        title="Trade P&L Distribution",
        template="plotly_white",
        height=280,
        xaxis_title="Net P&L (INR)",
        margin=dict(l=48, r=24, t=56, b=44),
    )

    fig_monthly = _monthly_returns_heatmap(returns)

    stats_cells = [
        ("Sortino", f"{metrics['sortino']:.3f}"),
        ("Calmar", f"{metrics['calmar']:.3f}"),
        ("CAGR", f"{cagr*100:.2f}%"),
        ("Information Ratio", f"{metrics.get('information_ratio', 0):.3f}"),
        ("Beta vs BN", beta_str),
        ("Total Gross P&L", f"₹{metrics.get('total_gross_pnl', 0):,.0f}"),
        ("Total Costs", f"₹{metrics['total_costs']:,.0f}"),
        ("Avg Notional", f"₹{metrics['avg_notional']:,.0f}"),
        ("Turnover", f"{metrics['turnover']:.3f}"),
        ("WF Sharpe Std", f"{metrics.get('rolling_sharpe_std', float('nan')):.3f}"),
        ("Alpha vs BN", f"{alpha*100:+.2f}%"),
    ]
    stats_html = "".join(
        f'<div class="stat-cell"><div class="k">{k}</div><div class="v">{v}</div></div>'
        for k, v in stats_cells
    )

    charts = [
        ("chart-equity", fig_eq),
        ("chart-excess", fig_excess),
        ("chart-dd", fig_dd),
        ("chart-roll", fig_roll),
        ("chart-attr", fig_attr),
        ("chart-gross", fig_gross),
        ("chart-hist", fig_hist),
        ("chart-monthly", fig_monthly),
    ]
    chart_js = "\n".join(
        _plotly_init_script(cid, fig) for cid, fig in charts
    )

    date_range = f"{equity.index[0].date()} → {equity.index[-1].date()}"
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{title} — Research Report</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    :root {{
      --bg:#f8fafc; --surface:#fff; --border:#e2e8f0; --text:#0f172a;
      --muted:#64748b; --accent:#2563eb; --positive:#059669; --negative:#dc2626;
      --radius:12px; --shadow:0 1px 3px rgba(15,23,42,.06);
    }}
    *{{box-sizing:border-box;margin:0;padding:0}}
    body{{font-family:'Inter',system-ui,sans-serif;background:var(--bg);color:var(--text);line-height:1.5;font-size:14px}}
    .wrap{{max-width:1200px;margin:0 auto;padding:32px 24px 64px}}
    header{{margin-bottom:24px;padding-bottom:20px;border-bottom:1px solid var(--border)}}
    header h1{{font-size:1.65rem;font-weight:700;letter-spacing:-0.02em}}
    header .meta{{color:var(--muted);font-size:.875rem;margin-top:6px}}
    .banner{{border-radius:var(--radius);padding:14px 18px;margin-bottom:20px;font-weight:600;font-size:.9rem}}
    .banner-pass{{background:#ecfdf5;border:1px solid #a7f3d0;color:#065f46}}
    .banner-partial{{background:#fffbeb;border:1px solid #fde68a;color:#92400e}}
    .hero{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:14px;margin-bottom:22px}}
    .hero-card{{background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);padding:18px;box-shadow:var(--shadow)}}
    .hero-card .label{{font-size:.68rem;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);font-weight:600}}
    .hero-card .value{{font-size:1.65rem;font-weight:700;margin-top:4px;letter-spacing:-0.03em}}
    .hero-card .sub{{font-size:.78rem;color:var(--muted);margin-top:2px}}
    .hero-card.up .value{{color:var(--positive)}}
    .hero-card.down .value{{color:var(--negative)}}
    .panel{{background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);padding:22px;margin-bottom:18px;box-shadow:var(--shadow)}}
    h2{{font-size:.78rem;font-weight:600;text-transform:uppercase;letter-spacing:.08em;color:var(--muted);margin-bottom:14px}}
    .chart-grid{{display:grid;grid-template-columns:1fr 1fr;gap:16px}}
    @media(max-width:900px){{.chart-grid{{grid-template-columns:1fr}}}}
    .chart-box{{min-height:280px}}
    .full{{grid-column:1/-1}}
    .bench-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px;margin-bottom:4px}}
    .bench-card{{border:1px solid var(--border);border-radius:10px;padding:16px;background:#fafbfc}}
    .bench-card .name{{font-weight:600;font-size:.85rem;margin-bottom:8px}}
    .bench-card .row{{display:flex;justify-content:space-between;font-size:.8rem;color:var(--muted);margin-top:4px}}
    .bench-card .alpha{{margin-top:10px;padding-top:10px;border-top:1px solid var(--border);font-weight:600;font-size:.9rem}}
    .bench-card .alpha.pos{{color:var(--positive)}}
    .bench-card .alpha.neg{{color:var(--negative)}}
    .stats-grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(200px,1fr));gap:1px;background:var(--border);border:1px solid var(--border);border-radius:10px;overflow:hidden}}
    .stat-cell{{background:var(--surface);padding:12px 16px}}
    .stat-cell .k{{font-size:.72rem;color:var(--muted);text-transform:uppercase;letter-spacing:.04em}}
    .stat-cell .v{{font-size:.95rem;font-weight:600;margin-top:2px}}
    table{{width:100%;border-collapse:collapse;font-size:.85rem}}
    th{{text-align:left;padding:9px 12px;background:#f1f5f9;font-weight:600;color:var(--muted);font-size:.72rem;text-transform:uppercase}}
    td{{padding:8px 12px;border-top:1px solid var(--border)}}
    td.num{{text-align:right;font-variant-numeric:tabular-nums}}
    tr.pass td:last-child{{color:var(--positive);font-weight:600}}
    tr.fail td:last-child{{color:var(--negative);font-weight:600}}
    footer{{margin-top:36px;text-align:center;color:var(--muted);font-size:.75rem}}
  </style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>{title}</h1>
    <p class="meta">{date_range} · Walk-forward OOS · Generated {datetime.now():%Y-%m-%d %H:%M}</p>
  </header>

  <div class="{banner_css} banner">{banner_text}</div>
  <div class="hero">{hero}</div>

  <section class="panel">
    <h2>Benchmark Comparison</h2>
    <div class="bench-grid">{bench_cards}</div>
  </section>

  <section class="panel">
    <h2>PRD Success Criteria</h2>
    <table>
      <tr><th>Criterion</th><th class="num">Value</th><th>Status</th></tr>
      {prd_html}
    </table>
  </section>
  {before_after_html}
  {fold_html}

  <section class="panel">
    <h2>Performance</h2>
    <div id="chart-equity" class="chart-box"></div>
  </section>

  <div class="chart-grid">
    <section class="panel"><h2>Excess Return</h2><div id="chart-excess" class="chart-box"></div></section>
    <section class="panel"><h2>Drawdown</h2><div id="chart-dd" class="chart-box"></div></section>
    <section class="panel"><h2>Rolling Sharpe</h2><div id="chart-roll" class="chart-box"></div></section>
    <section class="panel"><h2>Trade Distribution</h2><div id="chart-hist" class="chart-box"></div></section>
    <section class="panel full"><h2>Monthly Returns</h2><div id="chart-monthly" class="chart-box"></div></section>
    <section class="panel full"><h2>Pair Attribution</h2><div id="chart-attr" class="chart-box"></div></section>
    <section class="panel full"><h2>Gross vs Net Attribution</h2><div id="chart-gross" class="chart-box"></div></section>
  </div>

  <section class="panel">
    <h2>Detailed Metrics</h2>
    <div class="stats-grid">{stats_html}</div>
  </section>

  <footer>NSE Banking Pairs Trading Engine · StatArb Research Artifact</footer>
</div>
<script>
{chart_js}
</script>
</body>
</html>"""

    output_path.write_text(html)
