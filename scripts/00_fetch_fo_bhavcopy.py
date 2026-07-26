#!/usr/bin/env python3
"""Download NSE F&O bhavcopy for the six-bank futures universe (2017–2026)."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pairs_trading.execution.futures import (  # noqa: E402
    FO_UNIVERSE,
    build_continuous_futures,
    download_fo_bhavcopy_day,
    get_front_month_series,
    load_fo_bhavcopy,
)

DEFAULT_START = "2017-01-01"
DEFAULT_END = "2026-01-01"


def load_config() -> dict:
    with open(ROOT / "config" / "config.yaml") as f:
        cfg = yaml.safe_load(f)
    with open(ROOT / "config" / "strategy_params.yaml") as f:
        strategy = yaml.safe_load(f)
    data_cfg = strategy.get("data", {})
    cfg["fo_start"] = data_cfg.get("start_date", cfg["data"].get("start", DEFAULT_START))
    cfg["fo_end"] = data_cfg.get("end_date", DEFAULT_END)
    cfg["fo_symbols"] = FO_UNIVERSE
    return cfg


def main() -> None:
    cfg = load_config()
    raw_dir = ROOT / cfg["paths"]["raw_dir"]
    figures_dir = ROOT / cfg["paths"]["figures_dir"]
    figures_dir.mkdir(parents=True, exist_ok=True)

    start = pd.Timestamp(cfg["fo_start"])
    end = pd.Timestamp(cfg["fo_end"])
    symbols = cfg["fo_symbols"]

    print(f"Fetching F&O bhavcopy for {len(symbols)} symbols: {start.date()} → {end.date()}")

    trading_days = pd.bdate_range(start, end)
    session = None
    downloaded = 0
    skipped = 0

    for i, day in enumerate(trading_days):
        if i == 0:
            from pairs_trading.execution.futures import _nse_session

            session = _nse_session()

        result = download_fo_bhavcopy_day(day, raw_dir, symbols=symbols, session=session)
        if result is None or result.empty:
            skipped += 1
        else:
            downloaded += 1

        if (i + 1) % 100 == 0:
            print(f"  … {i + 1}/{len(trading_days)} days ({downloaded} saved, {skipped} missing)")

    print(f"Done: {downloaded} trading days cached, {skipped} unavailable (holidays / NSE gaps)")

    # Checkpoint A plot: raw front-month vs Panama-adjusted for HDFCBANK
    fo = load_fo_bhavcopy(raw_dir, "HDFCBANK", str(start.date()), str(end.date()))
    if fo.empty:
        print("No HDFCBANK futures data cached — skipping continuity plot.")
        return

    front = get_front_month_series(fo)
    continuous = build_continuous_futures(front, method="panama")

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(front.index, front["close"], label="Raw front-month", alpha=0.7, linewidth=1)
    ax.plot(
        continuous.index,
        continuous["adj_close"],
        label="Panama-adjusted",
        alpha=0.9,
        linewidth=1.2,
    )
    roll_days = front.index[front["rolled"]]
    ax.scatter(
        roll_days,
        front.loc[roll_days, "close"],
        color="red",
        s=12,
        alpha=0.5,
        label="Roll dates",
        zorder=3,
    )
    ax.set_title("HDFCBANK — Raw Front-Month vs Panama-Adjusted Continuous Futures")
    ax.set_xlabel("Date")
    ax.set_ylabel("Close (INR)")
    ax.legend()
    fig.tight_layout()
    plot_path = figures_dir / "00_futures_continuity.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"Saved continuity plot to {plot_path}")


if __name__ == "__main__":
    main()
