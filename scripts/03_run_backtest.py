#!/usr/bin/env python3
"""Run walk-forward backtest and compare look-ahead vs clean execution."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pairs_trading.analytics.metrics import max_drawdown, sharpe_ratio  # noqa: E402
from pairs_trading.backtest.engine import BacktestConfig  # noqa: E402
from pairs_trading.backtest.walkforward import generate_folds, run_walkforward  # noqa: E402
from pairs_trading.data.loader import fetch_risk_free_rate, load_panel  # noqa: E402


def load_configs() -> tuple[dict, dict, dict]:
    with open(ROOT / "config" / "config.yaml") as f:
        cfg = yaml.safe_load(f)
    with open(ROOT / "config" / "universe.yaml") as f:
        universe = yaml.safe_load(f)
    with open(ROOT / "config" / "strategy_params.yaml") as f:
        strategy = yaml.safe_load(f)
    cfg["symbols"] = universe["symbols"]
    return cfg, strategy, universe


def load_open_prices(interim_dir: Path, symbols: list[str]) -> pd.DataFrame:
    long_df = pd.read_parquet(interim_dir / "ohlcv_long.parquet")
    long_df["date"] = pd.to_datetime(long_df["date"])
    open_px = long_df.pivot(index="date", columns="symbol", values="open")
    return open_px[symbols].dropna(how="any")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Use 4Y train / 12M test, skip look-ahead compare")
    args = parser.parse_args()

    cfg, strategy, _ = load_configs()
    interim_dir = ROOT / cfg["paths"]["interim_dir"]
    processed_dir = ROOT / cfg["paths"]["processed_dir"]
    processed_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = ROOT / cfg["paths"]["figures_dir"]
    figures_dir.mkdir(parents=True, exist_ok=True)

    panel = load_panel(interim_dir, cfg["symbols"])
    prices_open = load_open_prices(interim_dir, cfg["symbols"])

    test_months = 12.0 if args.quick else 6.0
    folds = generate_folds(
        start=panel.index[0],
        end=panel.index[-1],
        train_years=4.0 if args.quick else 3.0,
        test_months=test_months,
        mode="expanding",
    )
    print(f"Generated {len(folds)} walk-forward folds")

    bt_config = BacktestConfig(initial_capital=1_000_000, sizing_method="vol_target", use_lookahead=False)

    result = run_walkforward(
        panel,
        folds,
        bt_config,
        coint_params=strategy["cointegration"],
        signal_params=strategy["signals"],
        prices_open=prices_open,
        max_pairs_per_fold=2 if args.quick else 3,
    )

    buggy = None
    if not args.quick:
        buggy_config = BacktestConfig(initial_capital=1_000_000, sizing_method="vol_target", use_lookahead=True)
        buggy = run_walkforward(
            panel, folds, buggy_config,
            coint_params=strategy["cointegration"],
            signal_params=strategy["signals"],
            prices_open=prices_open,
        )

    rf = fetch_risk_free_rate(str(panel.index[0].date()), str(panel.index[-1].date()))
    rf_daily = rf.reindex(result.returns.index).ffill() / 252

    sharpe_clean = sharpe_ratio(result.returns, rf_daily)
    sharpe_buggy = sharpe_ratio(buggy.returns, rf_daily) if buggy is not None else float("nan")
    max_dd, _, _ = max_drawdown(result.equity_curve)

    print(f"Clean Sharpe: {sharpe_clean:.3f}", end="")
    if buggy is not None:
        print(f" | Look-ahead Sharpe: {sharpe_buggy:.3f}")
    else:
        print()
    print(f"Max DD: {max_dd:.1%} | Trades: {result.metadata.get('n_trades', 0)}")
    print(f"Total costs: ₹{result.metadata.get('total_costs', 0):,.0f}")

    oos_start = folds[0].test_start if folds else panel.index[len(panel) // 2]

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(result.equity_curve.index, result.equity_curve.values, label="OOS (clean)", linewidth=1.5)
    if buggy is not None:
        ax.plot(buggy.equity_curve.index, buggy.equity_curve.values, label="Look-ahead bug", alpha=0.7)
    ax.axvline(oos_start, color="gray", linestyle="--", label="OOS start")
    ax.axvspan(panel.index[0], oos_start, alpha=0.05, color="blue", label="In-sample region")
    ax.set_title("Walk-Forward Equity Curve — Clean vs Look-Ahead")
    ax.set_ylabel("Equity (INR)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "05_equity_curve.png", dpi=150)
    plt.close(fig)

    result.equity_curve.to_frame("equity").to_parquet(
        ROOT / cfg["paths"]["processed_dir"] / "backtest_equity.parquet"
    )
    if not result.trades.empty:
        result.trades.to_parquet(ROOT / cfg["paths"]["processed_dir"] / "backtest_trades.parquet")

    print(f"Saved {figures_dir / '05_equity_curve.png'}")


if __name__ == "__main__":
    main()
