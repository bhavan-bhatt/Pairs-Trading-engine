#!/usr/bin/env python3

"""Grid search over signal parameters; save best OOS config."""



from __future__ import annotations



import copy

import itertools

import json

import sys

from pathlib import Path



import pandas as pd

import yaml



ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src"))



from pairs_trading.analytics.metrics import compute_summary_metrics  # noqa: E402

from pairs_trading.backtest.engine import BacktestConfig  # noqa: E402

from pairs_trading.backtest.walkforward import generate_folds, run_walkforward  # noqa: E402

from pairs_trading.data.loader import load_panel  # noqa: E402





def load_configs():

    with open(ROOT / "config" / "config.yaml") as f:

        cfg = yaml.safe_load(f)

    with open(ROOT / "config" / "universe.yaml") as f:

        universe = yaml.safe_load(f)

    with open(ROOT / "config" / "strategy_params.yaml") as f:

        strategy = yaml.safe_load(f)

    return cfg, strategy, universe





def main() -> None:

    cfg, strategy, universe = load_configs()

    interim_dir = ROOT / cfg["paths"]["interim_dir"]

    processed_dir = ROOT / cfg["paths"]["processed_dir"]

    processed_dir.mkdir(parents=True, exist_ok=True)



    panel_path = interim_dir / "panel_adj_close.parquet"

    if panel_path.exists():

        panel = pd.read_parquet(panel_path)

        panel.index = pd.to_datetime(panel.index)

        available = [s for s in universe["symbols"] if s in panel.columns]

        panel = panel[available]

    else:

        panel = load_panel(interim_dir, universe["symbols"])



    long_df = pd.read_parquet(interim_dir / "ohlcv_long.parquet")

    long_df["date"] = pd.to_datetime(long_df["date"])

    prices_open = long_df.pivot(index="date", columns="symbol", values="open")



    bn_path = interim_dir / "bank_nifty.parquet"

    bank_nifty = None

    if bn_path.exists():

        bn_df = pd.read_parquet(bn_path)

        bank_nifty = bn_df.set_index("date")["adj_close"]

        bank_nifty.index = pd.to_datetime(bank_nifty.index)



    wf_cfg = strategy.get("walkforward", {})

    folds = generate_folds(

        panel.index[0],

        panel.index[-1],

        train_years=wf_cfg.get("train_years", 4.0),

        test_months=wf_cfg.get("test_months", 6.0),

        mode=wf_cfg.get("mode", "expanding"),

    )



    bt_yaml = strategy["backtest"]

    bt_config = BacktestConfig(

        initial_capital=bt_yaml.get("initial_capital", 1_000_000),

        max_active_pairs=bt_yaml.get("max_active_pairs", 5),

        min_notional_frac=bt_yaml.get("min_notional_frac", 0.08),

        max_notional_frac=bt_yaml.get("max_notional_frac", 0.25),

        target_annual_vol=bt_yaml.get("target_annual_vol", 0.12),

        min_holding_days=bt_yaml.get("min_holding_days", 5),

        spread_pnl_mode=not bt_yaml.get("use_share_engine", True),

    )



    grid = {

        "entry_threshold": [2.0, 2.25, 2.5, 2.75],

        "exit_threshold": [0.20, 0.25, 0.30],

        "min_train_sharpe": [0.8, 1.0, 1.2],

    }



    keys = list(grid.keys())

    combos = list(itertools.product(*grid.values()))

    print(f"Sweeping {len(combos)} parameter combinations on {len(folds)} folds...")



    results = []

    filter_params = strategy.get("filters", {})

    best_score = -999.0

    best_params = None

    best_metrics = None



    for combo in combos:

        overrides = dict(zip(keys, combo))

        sig_params = copy.deepcopy(strategy["signals"])

        sig_params.update(overrides)



        result = run_walkforward(

            panel,

            folds,

            bt_config,

            coint_params=strategy["cointegration"],

            signal_params=sig_params,

            filter_params=filter_params,

            prices_open=prices_open,

            max_pairs_per_fold=bt_yaml.get("max_active_pairs", 5),

            market_index=bank_nifty,

        )

        if result.equity_curve.empty:

            continue



        rf = pd.Series(0.0, index=result.returns.index)

        m = compute_summary_metrics(result, rf, n_trials=1)

        score = m["sharpe"] if m["total_return"] > 0 else m["sharpe"] - 2.0

        row = {**overrides, **{k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()}}

        results.append(row)



        if score > best_score and m["total_return"] > 0:

            best_score = score

            best_params = overrides

            best_metrics = m



    sweep_df = pd.DataFrame(results)

    sweep_df.to_parquet(processed_dir / "parameter_sweep_results.parquet", index=False)



    out = {

        "best_params": best_params,

        "best_metrics": {k: float(v) if isinstance(v, (float, int)) else v for k, v in (best_metrics or {}).items()},

        "n_combos": len(combos),

        "n_valid": len(results),

    }

    with open(processed_dir / "parameter_sweep_best.json", "w") as f:

        json.dump(out, f, indent=2, default=str)



    if best_params:

        tuned = copy.deepcopy(strategy)

        tuned["signals"].update(best_params)

        tuned_path = ROOT / "config" / "strategy_params_tuned.yaml"

        with open(tuned_path, "w") as f:

            yaml.dump(tuned, f, default_flow_style=False, sort_keys=False)

        print(f"Best params: {best_params}")

        print(f"Best Sharpe: {best_metrics['sharpe']:.3f}, Return: {best_metrics['total_return']:.2%}")

        print(f"Saved tuned config → {tuned_path}")

    else:

        print("No positive-return configuration found in sweep.")





if __name__ == "__main__":

    main()

