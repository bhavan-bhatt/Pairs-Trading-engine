#!/usr/bin/env python3
"""Fetch and validate NSE banking universe data."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pairs_trading.data.loader import (  # noqa: E402
    fetch_bank_nifty,
    fetch_ohlcv,
    fetch_risk_free_rate,
)


def load_config() -> dict:
    with open(ROOT / "config" / "config.yaml") as f:
        cfg = yaml.safe_load(f)
    with open(ROOT / "config" / "universe.yaml") as f:
        universe = yaml.safe_load(f)
    cfg["symbols"] = universe["symbols"]
    return cfg


def main() -> None:
    cfg = load_config()
    interim_dir = ROOT / cfg["paths"]["interim_dir"]
    raw_dir = ROOT / cfg["paths"]["raw_dir"]
    figures_dir = ROOT / cfg["paths"]["figures_dir"]
    interim_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    start = cfg["data"]["start"]
    end = cfg["data"].get("end")
    symbols = cfg["symbols"]

    print(f"Fetching {len(symbols)} banking symbols from {start}...")
    ohlcv = fetch_ohlcv(
        symbols=symbols,
        start=start,
        end=end,
        source=cfg["data"]["source"],
        cache_dir=raw_dir,
    )
    ohlcv.to_parquet(interim_dir / "ohlcv_long.parquet", index=False)

    panel = ohlcv.pivot(index="date", columns="symbol", values="adj_close")
    panel.index = pd.to_datetime(panel.index)
    panel = panel.dropna(how="any")
    panel.to_parquet(interim_dir / "panel_adj_close.parquet")

    print(f"Panel shape: {panel.shape} (dates × symbols)")

    bank_nifty = fetch_bank_nifty(start, end, raw_dir)
    bank_nifty.to_parquet(interim_dir / "bank_nifty.parquet", index=False)

    rf = fetch_risk_free_rate(start, end)
    rf.to_frame().to_parquet(interim_dir / "risk_free_rate.parquet")

    # Data quality plot
    fig, ax = plt.subplots(figsize=(14, 8))
    log_prices = np.log(panel)  # noqa: F821 — fix import
    for col in log_prices.columns:
        ax.plot(log_prices.index, log_prices[col], label=col, alpha=0.8)
    ax.set_title("Log Adjusted Close — NSE Banking Universe")
    ax.set_xlabel("Date")
    ax.set_ylabel("Log Price")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(figures_dir / "00_data_quality.png", dpi=150)
    plt.close(fig)

    print(f"Saved data to {interim_dir}")
    print(f"Saved quality plot to {figures_dir / '00_data_quality.png'}")


if __name__ == "__main__":
    main()
