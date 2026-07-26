#!/usr/bin/env python3
"""Screen all 66 banking pairs for cointegration."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pairs_trading.data.loader import load_panel  # noqa: E402
from pairs_trading.stats.cointegration import screen_all_pairs  # noqa: E402


def load_configs() -> tuple[dict, dict]:
    with open(ROOT / "config" / "config.yaml") as f:
        cfg = yaml.safe_load(f)
    with open(ROOT / "config" / "universe.yaml") as f:
        universe = yaml.safe_load(f)
    with open(ROOT / "config" / "strategy_params.yaml") as f:
        strategy = yaml.safe_load(f)
    cfg["symbols"] = universe["symbols"]
    return cfg, strategy


def main() -> None:
    cfg, strategy = load_configs()
    interim_dir = ROOT / cfg["paths"]["interim_dir"]
    processed_dir = ROOT / cfg["paths"]["processed_dir"]
    figures_dir = ROOT / cfg["paths"]["figures_dir"]
    processed_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    panel = load_panel(interim_dir, cfg["symbols"])
    coint_cfg = strategy["cointegration"]

    print(f"Screening {len(cfg['symbols'])} symbols → C({len(cfg['symbols'])}, 2) pairs...")
    results = screen_all_pairs(
        panel,
        min_half_life=coint_cfg["min_half_life"],
        max_half_life=coint_cfg["max_half_life"],
        p_threshold=coint_cfg["p_threshold"],
        multiple_testing=coint_cfg.get("multiple_testing", "holm"),
        min_ic=coint_cfg.get("min_ic", 0.04),
        min_trades_per_year=coint_cfg.get("min_expected_trades_per_year", 8.0),
        min_ar1=strategy.get("signals", {}).get("min_spread_autocorr", 0.65),
        entry_z=strategy.get("signals", {}).get("entry_threshold", 2.0),
        exit_z=strategy.get("signals", {}).get("exit_threshold", 0.5),
        fast=True,
    )
    results.to_parquet(processed_dir / "pair_screening.parquet", index=False)

    tradable = results[results["is_tradable"]]
    print(f"Tradable pairs: {len(tradable)}")
    if "holm_reject" in results.columns:
        holm_pass = results[results["holm_reject"]]
    else:
        holm_pass = results[results["eg_pvalue_adjusted"] < coint_cfg["p_threshold"]]
    print(f"Holm-pass pairs: {len(holm_pass)}")
    if len(tradable) > 0:
        print(
            tradable[
                ["pair", "holm_pvalue", "ic", "expected_trades_per_year", "half_life_days", "hurst"]
            ].head(10)
        )

    # Heatmap of p-values
    symbols = list(panel.columns)
    n = len(symbols)
    pval_matrix = np.ones((n, n))
    for _, row in results.iterrows():
        a, b = row["pair"]
        i, j = symbols.index(a), symbols.index(b)
        pval_matrix[i, j] = row["eg_pvalue"]
        pval_matrix[j, i] = row["eg_pvalue"]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    sns.heatmap(
        pval_matrix,
        xticklabels=symbols,
        yticklabels=symbols,
        annot=False,
        cmap="RdYlGn_r",
        vmin=0,
        vmax=0.2,
        ax=axes[0],
    )
    axes[0].set_title("Engle-Granger p-values")

    scatter = results.dropna(subset=["half_life_days", "hurst"])
    colors = scatter["is_tradable"].map({True: "green", False: "gray"})
    axes[1].scatter(scatter["half_life_days"], scatter["hurst"], c=colors, alpha=0.7)
    axes[1].axhline(0.5, color="red", linestyle="--", alpha=0.5, label="H=0.5")
    axes[1].set_xlabel("Half-life (days)")
    axes[1].set_ylabel("Hurst exponent")
    axes[1].set_title("Half-life vs Hurst")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(figures_dir / "01_pair_ranking.png", dpi=150)
    plt.close(fig)

    print(f"Saved screening results to {processed_dir / 'pair_screening.parquet'}")
    print(f"Saved figure to {figures_dir / '01_pair_ranking.png'}")


if __name__ == "__main__":
    main()
