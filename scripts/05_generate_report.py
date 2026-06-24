#!/usr/bin/env python3
"""Generate publication-quality tearsheet from backtest results."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pairs_trading.analytics.metrics import sharpe_ratio  # noqa: E402
from pairs_trading.backtest.engine import BacktestResult  # noqa: E402
from pairs_trading.data.loader import fetch_risk_free_rate  # noqa: E402
from pairs_trading.viz.tearsheet import generate_tearsheet  # noqa: E402


def main() -> None:
    with open(ROOT / "config" / "config.yaml") as f:
        cfg = yaml.safe_load(f)

    processed_dir = ROOT / cfg["paths"]["processed_dir"]
    figures_dir = ROOT / cfg["paths"]["figures_dir"]
    interim_dir = ROOT / cfg["paths"]["interim_dir"]
    reports_dir = ROOT / cfg["paths"]["reports_dir"]
    reports_dir.mkdir(parents=True, exist_ok=True)

    equity_path = processed_dir / "backtest_equity.parquet"
    if not equity_path.exists():
        print("Run scripts/03_run_backtest.py first")
        sys.exit(1)

    equity = pd.read_parquet(equity_path)["equity"]
    returns = equity.pct_change().fillna(0)
    trades = pd.DataFrame()
    trades_path = processed_dir / "backtest_trades.parquet"
    if trades_path.exists():
        trades = pd.read_parquet(trades_path)

    result = BacktestResult(
        equity_curve=equity,
        returns=returns,
        trades=trades,
        positions=pd.DataFrame(),
        pair_attribution=pd.DataFrame(),
        metadata={"n_trades": len(trades), "total_costs": trades.get("costs", pd.Series()).sum()},
    )

    bank_nifty = pd.read_parquet(interim_dir / "bank_nifty.parquet")
    bn = bank_nifty.set_index("date")["adj_close"]
    bn.index = pd.to_datetime(bn.index)

    rf = fetch_risk_free_rate(str(equity.index[0].date()), str(equity.index[-1].date()))
    rf_daily = rf.reindex(returns.index).ffill() / 252

    output_png = reports_dir / "tearsheets" / "banking_statarb_tearsheet.png"
    generate_tearsheet(
        result,
        benchmark=bn,
        output_path=output_png,
        title="NSE Banking StatArb",
        rf=rf_daily,
        is_oos_split=equity.index[len(equity) // 3],
    )

    sr = sharpe_ratio(returns, rf_daily)
    print(f"Sharpe: {sr:.3f}")
    print(f"Tearsheet saved to {output_png}")
    print(f"HTML report: {output_png.with_suffix('.html')}")


if __name__ == "__main__":
    main()
