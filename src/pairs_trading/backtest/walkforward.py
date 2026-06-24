"""Walk-forward backtesting with out-of-sample stitching."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from pairs_trading.backtest.engine import BacktestConfig, BacktestResult, run_backtest
from pairs_trading.filters.kalman import KalmanHedgeRatio, kalman_spread
from pairs_trading.signals.zscore import generate_signals, halflife_calibrated_zscore
from pairs_trading.stats.cointegration import screen_all_pairs
from pairs_trading.stats.ou_process import calibrate_ou_ols


@dataclass
class WalkForwardFold:
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def generate_folds(
    start: pd.Timestamp,
    end: pd.Timestamp,
    train_years: float = 3.0,
    test_months: float = 6.0,
    mode: str = "expanding",
) -> list[WalkForwardFold]:
    """
    For each fold:
      - mode='expanding': train_start fixed, train_end grows
      - mode='rolling': both train_start and train_end shift
    """
    start = pd.Timestamp(start)
    end = pd.Timestamp(end)
    train_delta = pd.DateOffset(years=train_years)
    test_delta = pd.DateOffset(months=test_months)

    folds: list[WalkForwardFold] = []
    train_start = start
    train_end = start + train_delta
    test_start = train_end + pd.Timedelta(days=1)
    test_end = test_start + test_delta - pd.Timedelta(days=1)

    while test_end <= end:
        folds.append(
            WalkForwardFold(
                train_start=train_start,
                train_end=train_end,
                test_start=test_start,
                test_end=test_end,
            )
        )
        if mode == "expanding":
            train_end = test_end
        else:
            train_start = train_start + test_delta
            train_end = train_end + test_delta
        test_start = train_end + pd.Timedelta(days=1)
        test_end = test_start + test_delta - pd.Timedelta(days=1)

    return folds


def run_walkforward(
    panel: pd.DataFrame,
    folds: list[WalkForwardFold],
    config: BacktestConfig,
    coint_params: Optional[dict] = None,
    signal_params: Optional[dict] = None,
    prices_open: Optional[pd.DataFrame] = None,
    max_pairs_per_fold: int = 3,
) -> BacktestResult:
    """
    For each fold:
      1. Run cointegration screen on train window
      2. Calibrate Kalman + OU on train window
      3. Apply signals to test window with ZERO refit on test data
      4. Stitch test-window returns into a single continuous OOS curve
    """
    coint_params = coint_params or {}
    signal_params = signal_params or {}

    all_signals: dict[tuple[str, str], pd.DataFrame] = {}
    all_betas: dict[tuple[str, str], pd.Series] = {}
    all_spread_rets: dict[tuple[str, str], pd.Series] = {}
    fold_meta: list[dict] = []

    for fold in folds:
        train_panel = panel.loc[fold.train_start : fold.train_end]
        screening = screen_all_pairs(
            train_panel,
            min_half_life=coint_params.get("min_half_life", 5.0),
            max_half_life=coint_params.get("max_half_life", 60.0),
            p_threshold=coint_params.get("p_threshold", 0.05),
            multiple_testing=coint_params.get("multiple_testing", "holm"),
            fast=True,
        )
        tradable = screening[screening["is_tradable"]].head(max_pairs_per_fold)

        if tradable.empty:
            tradable = screening.nsmallest(max_pairs_per_fold, "eg_pvalue_adjusted")

        fold_pairs = [tuple(row["pair"]) for _, row in tradable.iterrows()]

        for pair in fold_pairs:
            y_sym, x_sym = pair
            train = panel.loc[fold.train_start : fold.train_end, [y_sym, x_sym]].dropna()
            if len(train) < 60:
                continue

            log_y = np.log(train[y_sym])
            log_x = np.log(train[x_sym])
            kf = KalmanHedgeRatio()
            train_state = kf.fit(log_y, log_x)
            spread_train = kalman_spread(log_y, log_x, train_state)
            try:
                ou = calibrate_ou_ols(spread_train)
            except Exception:
                continue

            # Test window: Kalman initialized from train end, causal forward pass
            test = panel.loc[fold.test_start : fold.test_end, [y_sym, x_sym]].dropna()
            if test.empty:
                continue

            kf_test = KalmanHedgeRatio(beta_0=train_state.beta[-1], P_0=train_state.P[-1])
            log_y_test = np.log(test[y_sym])
            log_x_test = np.log(test[x_sym])
            test_state = kf_test.fit(log_y_test, log_x_test)
            spread_test = kalman_spread(log_y_test, log_x_test, test_state)

            z = halflife_calibrated_zscore(
                spread_test,
                ou,
                scale=signal_params.get("halflife_scale", 4.0),
                min_lookback=signal_params.get("min_lookback", 10),
            )
            sig = generate_signals(
                z,
                entry_threshold=signal_params.get("entry_threshold", 2.0),
                exit_threshold=signal_params.get("exit_threshold", 0.5),
                stop_loss_z=signal_params.get("stop_loss_z", 4.0),
            )
            sig["zscore"] = z
            beta = pd.Series(test_state.beta[:, 0], index=test.index)

            if pair not in all_signals:
                all_signals[pair] = sig
                all_betas[pair] = beta
                all_spread_rets[pair] = spread_test.pct_change()
            else:
                all_signals[pair] = pd.concat([all_signals[pair], sig])
                all_betas[pair] = pd.concat([all_betas[pair], beta])
                all_spread_rets[pair] = pd.concat(
                    [all_spread_rets[pair], spread_test.pct_change()]
                )

        fold_meta.append({"fold": fold, "pairs": fold_pairs})

    if not all_signals:
        empty = pd.Series(dtype=float)
        return BacktestResult(
            equity_curve=empty,
            returns=empty,
            trades=pd.DataFrame(),
            positions=pd.DataFrame(),
            pair_attribution=pd.DataFrame(),
            metadata={"folds": fold_meta, "error": "no pairs selected"},
        )

    test_dates = panel.index[
        (panel.index >= folds[0].test_start) & (panel.index <= folds[-1].test_end)
    ]
    test_prices = panel.loc[test_dates]

    result = run_backtest(
        pair_signals=all_signals,
        pair_betas=all_betas,
        prices=test_prices,
        config=config,
        spread_returns=all_spread_rets,
        prices_open=prices_open.loc[test_dates] if prices_open is not None else None,
    )
    result.metadata["folds"] = fold_meta
    result.metadata["mode"] = "walkforward_oos"
    return result
