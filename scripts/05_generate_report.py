#!/usr/bin/env python3

"""Generate publication-quality tearsheet from backtest results."""



from __future__ import annotations



import json

import sys

from pathlib import Path



import pandas as pd

import yaml



ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))



from pairs_trading.analytics.metrics import compute_summary_metrics  # noqa: E402

from pairs_trading.backtest.engine import BacktestResult  # noqa: E402

from pairs_trading.data.loader import fetch_risk_free_rate  # noqa: E402

from pairs_trading.viz.report_html import generate_html_report  # noqa: E402

from pairs_trading.viz.tearsheet import generate_tearsheet  # noqa: E402





def main() -> None:

    with open(ROOT / "config" / "config.yaml") as f:

        cfg = yaml.safe_load(f)

    with open(ROOT / "config" / "strategy_params.yaml") as f:

        strategy = yaml.safe_load(f)



    processed_dir = ROOT / cfg["paths"]["processed_dir"]

    interim_dir = ROOT / cfg["paths"]["interim_dir"]

    reports_dir = ROOT / cfg["paths"]["reports_dir"]

    reports_dir.mkdir(parents=True, exist_ok=True)



    equity_path = processed_dir / "backtest_equity.parquet"

    if not equity_path.exists():

        print("Run scripts/03_run_backtest.py first")

        sys.exit(1)



    equity = pd.read_parquet(equity_path)["equity"]

    returns = equity.pct_change().fillna(0)

    trades = pd.read_parquet(processed_dir / "backtest_trades.parquet") if (

        processed_dir / "backtest_trades.parquet"

    ).exists() else pd.DataFrame()

    positions = pd.read_parquet(processed_dir / "backtest_positions.parquet") if (

        processed_dir / "backtest_positions.parquet"

    ).exists() else pd.DataFrame()



    meta = {}

    metrics_path = processed_dir / "backtest_metrics.json"

    if metrics_path.exists():

        meta = json.loads(metrics_path.read_text())



    bocpd_probs = None

    bocpd_path = processed_dir / "backtest_bocpd_probs.parquet"

    if bocpd_path.exists():

        bocpd_probs = pd.read_parquet(bocpd_path)["p_change"]



    regime_series = None

    regime_path = processed_dir / "backtest_regime_series.parquet"

    if regime_path.exists():

        regime_series = pd.read_parquet(regime_path)



    pair_spreads: dict[tuple[str, str], pd.Series] = {}

    spreads_path = processed_dir / "backtest_pair_spreads.parquet"

    if spreads_path.exists():

        spreads_df = pd.read_parquet(spreads_path)

        spreads_df["date"] = pd.to_datetime(spreads_df["date"])

        for (y_sym, x_sym), grp in spreads_df.groupby(["pair_y", "pair_x"]):

            pair_spreads[(y_sym, x_sym)] = grp.set_index("date")["spread"].sort_index()



    fold_metrics = pd.DataFrame()

    fold_path = processed_dir / "backtest_fold_metrics.parquet"

    if fold_path.exists():

        fold_metrics = pd.read_parquet(fold_path)



    result = BacktestResult(

        equity_curve=equity,

        returns=returns,

        trades=trades,

        positions=positions,

        pair_attribution=pd.DataFrame(),

        metadata={

            "n_trades": meta.get("n_trades", len(trades)),

            "total_costs": meta.get("total_costs", 0),

            "n_pairs": meta.get("n_pairs", 0),

            "cost_bridge": meta.get("cost_bridge"),

        },

    )



    bank_nifty = pd.read_parquet(interim_dir / "bank_nifty.parquet")

    bn = bank_nifty.set_index("date")["adj_close"]

    bn.index = pd.to_datetime(bn.index)



    rf = fetch_risk_free_rate(str(equity.index[0].date()), str(equity.index[-1].date()))

    rf_daily = rf.reindex(returns.index).ffill() / 252

    bench_ret = bn.reindex(returns.index).ffill().pct_change().fillna(0)



    oos_start = pd.Timestamp(meta.get("oos_start", equity.index[len(equity) // 3]))

    n_trials = meta.get("n_trials", 66)

    baseline = strategy.get("baseline", {})



    output_png = reports_dir / "tearsheets" / "banking_statarb_tearsheet.png"

    output_html = reports_dir / "tearsheets" / "banking_statarb_tearsheet.html"

    output_plotly = reports_dir / "tearsheets" / "banking_statarb_tearsheet_3x3.html"



    generate_tearsheet(

        result,

        benchmark=bn,

        output_path=output_plotly.with_suffix(".png"),

        title="NSE Financial Sector StatArb",

        rf=rf_daily,

        is_oos_split=oos_start,

        bocpd_probs=bocpd_probs,

        regime_series=regime_series,

        pair_spreads=pair_spreads or None,

    )

    generate_html_report(

        result,

        benchmark=bn,

        output_path=output_html,

        title="NSE Financial Sector StatArb",

        rf=rf_daily,

        oos_start=oos_start,

        n_trials=n_trials,

        baseline=baseline,

        fold_metrics=fold_metrics,

    )



    m = compute_summary_metrics(result, rf_daily, bench_ret, n_trials=n_trials)

    print(f"Sharpe: {m['sharpe']:.3f} | Max DD: {m['max_drawdown']:.1%} | Return: {m['total_return']:.2%}")

    print(f"Beta: {m.get('beta', float('nan')):.3f} | IR: {m.get('information_ratio', 0):.3f}")

    print(f"PNG: {output_png}")

    print(f"Plotly 3×3: {output_plotly}")

    print(f"HTML: {output_html}")





if __name__ == "__main__":

    main()

