#!/usr/bin/env python3
"""Train HMM regime detector on banking sector features."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pairs_trading.data.loader import load_panel  # noqa: E402
from pairs_trading.filters.kalman import KalmanHedgeRatio, kalman_spread  # noqa: E402
from pairs_trading.ml.regime_hmm import GaussianHMMRegimeDetector, build_regime_features  # noqa: E402


def main() -> None:
    with open(ROOT / "config" / "config.yaml") as f:
        cfg = yaml.safe_load(f)
    with open(ROOT / "config" / "universe.yaml") as f:
        universe = yaml.safe_load(f)

    interim_dir = ROOT / cfg["paths"]["interim_dir"]
    figures_dir = ROOT / cfg["paths"]["figures_dir"]
    processed_dir = ROOT / cfg["paths"]["processed_dir"]
    processed_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    panel = load_panel(interim_dir, universe["symbols"])
    bank_nifty = pd.read_parquet(interim_dir / "bank_nifty.parquet")
    bn = bank_nifty.set_index("date")["adj_close"] if "date" in bank_nifty.columns else bank_nifty["adj_close"]
    bn.index = pd.to_datetime(bn.index)

    # Use top pair proxy: HDFCBANK vs ICICIBANK spread
    y_sym, x_sym = "HDFCBANK", "ICICIBANK"
    log_y = np.log(panel[y_sym])
    log_x = np.log(panel[x_sym])
    kf = KalmanHedgeRatio()
    state = kf.fit_mle(log_y, log_x)
    spread = kalman_spread(log_y, log_x, state)

    features = build_regime_features(bn.reindex(panel.index).ffill(), spread)
    detector = GaussianHMMRegimeDetector(n_states=3, seed=cfg.get("seed", 42))
    detector.fit(features)

    regimes = detector.predict_regime(features)
    labels = detector.label_regimes(bn.pct_change().reindex(regimes.index), regimes)
    print("Regime labels:", labels)

    features.to_parquet(processed_dir / "regime_features.parquet")
    regimes.to_frame("regime").to_parquet(processed_dir / "regime_states.parquet")

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(bn.reindex(regimes.index), color="black", linewidth=0.8, label="Bank Nifty")
    for state, label in labels.items():
        mask = regimes == state
        ax.scatter(
            regimes.index[mask],
            bn.reindex(regimes.index)[mask],
            s=8,
            label=f"{label} (state {state})",
            alpha=0.6,
        )
    ax.set_title("HMM Regimes on Bank Nifty")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "06_regime_hmm.png", dpi=150)
    plt.close(fig)
    print(f"Saved {figures_dir / '06_regime_hmm.png'}")


if __name__ == "__main__":
    main()
