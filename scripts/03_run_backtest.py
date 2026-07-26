#!/usr/bin/env python3

"""Run walk-forward backtest with PRD-tuned v2 parameters."""



from __future__ import annotations



import argparse

import json

import sys

from pathlib import Path



import matplotlib.pyplot as plt

import pandas as pd

import yaml



ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))



from pairs_trading.analytics.metrics import compute_summary_metrics  # noqa: E402

from pairs_trading.backtest.engine import BacktestConfig  # noqa: E402

from pairs_trading.backtest.walkforward import generate_folds, run_walkforward  # noqa: E402

from pairs_trading.data.loader import fetch_risk_free_rate, load_panel  # noqa: E402





def load_configs():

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

    available = [s for s in symbols if s in open_px.columns]

    return open_px[available]





def n_pair_combinations(n_symbols: int) -> int:

    return n_symbols * (n_symbols - 1) // 2





def main() -> None:

    parser = argparse.ArgumentParser()

    parser.add_argument("--quick", action="store_true", help="12-month test folds")

    parser.add_argument("--params", type=str, default=None, help="Override strategy_params YAML path")

    args = parser.parse_args()



    cfg, strategy, universe = load_configs()

    if args.params:

        with open(args.params) as f:

            strategy = yaml.safe_load(f)



    interim_dir = ROOT / cfg["paths"]["interim_dir"]

    processed_dir = ROOT / cfg["paths"]["processed_dir"]

    figures_dir = ROOT / cfg["paths"]["figures_dir"]

    processed_dir.mkdir(parents=True, exist_ok=True)

    figures_dir.mkdir(parents=True, exist_ok=True)



    panel_path = interim_dir / "panel_adj_close.parquet"

    if panel_path.exists():

        panel_full = pd.read_parquet(panel_path)

        panel_full.index = pd.to_datetime(panel_full.index)

        available_syms = [s for s in universe["symbols"] if s in panel_full.columns]

        panel = panel_full[available_syms].ffill().bfill()

    else:

        panel = load_panel(interim_dir, cfg["symbols"])



    prices_open = load_open_prices(interim_dir, list(panel.columns))

    bt_cfg_yaml = strategy.get("backtest", {})

    wf_cfg = strategy.get("walkforward", {})

    filter_params = strategy.get("filters", {})



    folds = generate_folds(

        start=panel.index[0],

        end=panel.index[-1],

        train_years=wf_cfg.get("train_years", 4.0),

        test_months=12.0 if args.quick else wf_cfg.get("test_months", 6.0),

        mode=wf_cfg.get("mode", "expanding"),

    )

    print(f"Panel: {panel.shape[0]} days × {panel.shape[1]} symbols")

    print(f"Generated {len(folds)} walk-forward folds")



    use_share = bt_cfg_yaml.get("use_share_engine", True)

    bt_config = BacktestConfig(

        initial_capital=bt_cfg_yaml.get("initial_capital", 1_000_000),

        leverage=bt_cfg_yaml.get("leverage", 1.0),

        sizing_method="vol_target",

        target_annual_vol=bt_cfg_yaml.get("target_annual_vol", 0.12),

        max_active_pairs=bt_cfg_yaml.get("max_active_pairs", 5),

        min_notional_frac=bt_cfg_yaml.get("min_notional_frac", 0.08),

        max_notional_frac=bt_cfg_yaml.get("max_notional_frac", 0.25),

        min_holding_days=bt_cfg_yaml.get("min_holding_days", 5),

        use_lookahead=False,

        spread_pnl_mode=not use_share,

        use_fo_costs=strategy.get("costs", {}).get("model", "cash") == "fo",

    )



    bank_nifty = None

    bn_path = interim_dir / "bank_nifty.parquet"

    if bn_path.exists():

        bn_df = pd.read_parquet(bn_path)

        bank_nifty = bn_df.set_index("date")["adj_close"]

        bank_nifty.index = pd.to_datetime(bank_nifty.index)



    max_pairs = bt_cfg_yaml.get("max_active_pairs", 5)

    result = run_walkforward(

        panel,

        folds,

        bt_config,

        coint_params=strategy["cointegration"],

        signal_params=strategy["signals"],

        filter_params=filter_params,

        prices_open=prices_open,

        max_pairs_per_fold=max_pairs,

        market_index=bank_nifty,

        walkforward_params=wf_cfg,

    )



    rf = fetch_risk_free_rate(str(panel.index[0].date()), str(panel.index[-1].date()))

    rf_daily = rf.reindex(result.returns.index).ffill() / 252

    bench_ret = None

    if bank_nifty is not None:

        bench_ret = bank_nifty.reindex(result.returns.index).ffill().pct_change().fillna(0)



    n_trials = n_pair_combinations(len(panel.columns))

    metrics = compute_summary_metrics(result, rf_daily, bench_ret, n_trials=n_trials)



    fold_df = pd.DataFrame(result.metadata.get("fold_metrics", []))

    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics.items()}, indent=2))

    if not fold_df.empty:

        print("\nPer-fold metrics:")

        print(fold_df[["fold", "sharpe", "total_return", "n_trades"]].to_string(index=False))



    oos_start = folds[0].test_start if folds else panel.index[len(panel) // 2]

    fig, ax = plt.subplots(figsize=(14, 6))

    if not result.equity_curve.empty:

        ax.plot(result.equity_curve.index, result.equity_curve.values, linewidth=1.5, label="OOS Strategy")

    ax.axvline(oos_start, color="gray", linestyle="--", label="OOS start")

    ax.set_title("Walk-Forward OOS Equity Curve (v2)")

    ax.set_ylabel("Equity (INR)")

    ax.legend()

    fig.tight_layout()

    fig.savefig(figures_dir / "05_equity_curve.png", dpi=150)

    plt.close(fig)



    if not result.equity_curve.empty:

        result.equity_curve.to_frame("equity").to_parquet(processed_dir / "backtest_equity.parquet")

    if not result.positions.empty:

        result.positions.to_parquet(processed_dir / "backtest_positions.parquet", index=False)

    if not result.trades.empty:

        result.trades.to_parquet(processed_dir / "backtest_trades.parquet")

    if not fold_df.empty:

        fold_df.to_parquet(processed_dir / "backtest_fold_metrics.parquet", index=False)



    bocpd = result.metadata.get("bocpd_probs")
    if bocpd is not None and len(bocpd):
        pd.Series(bocpd).sort_index().to_frame("p_change").to_parquet(
            processed_dir / "backtest_bocpd_probs.parquet"
        )

    regime_df = result.metadata.get("regime_series")
    if regime_df is not None and len(regime_df):
        regime_df.to_parquet(processed_dir / "backtest_regime_series.parquet")

    spreads = result.metadata.get("pair_spreads") or {}
    if spreads:
        spread_rows = []
        for (y_sym, x_sym), spread_s in spreads.items():
            for dt, val in spread_s.items():
                spread_rows.append(
                    {"pair_y": y_sym, "pair_x": x_sym, "date": dt, "spread": float(val)}
                )
        if spread_rows:
            pd.DataFrame(spread_rows).to_parquet(processed_dir / "backtest_pair_spreads.parquet")

    payload = {
        **metrics,
        "n_pairs": result.metadata.get("n_pairs", 0),
        "n_symbols": len(panel.columns),
        "n_trials": n_trials,
        "oos_start": str(oos_start.date()),
        "strategy_version": "v2",
    }
    cost_bridge = result.metadata.get("cost_bridge")
    if cost_bridge:
        payload["cost_bridge"] = cost_bridge

    with open(processed_dir / "backtest_metrics.json", "w") as f:

        json.dump(payload, f, indent=2, default=str)



    print(f"Saved artifacts to {processed_dir}")





if __name__ == "__main__":

    main()

