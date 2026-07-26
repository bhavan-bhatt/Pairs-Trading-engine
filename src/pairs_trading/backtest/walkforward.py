"""Walk-forward backtesting with out-of-sample stitching."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from pairs_trading.backtest.engine import BacktestConfig, BacktestResult, run_backtest
from pairs_trading.filters.kalman import KalmanHedgeRatio, fit_with_regime_awareness, kalman_spread
from pairs_trading.filters.pair_quality import (
    bocpd_entry_allow,
    bocpd_force_exit,
    oos_half_life_ok,
    pair_passes_stability_gate,
)
from pairs_trading.ml.change_point import bayesian_online_change_point
from pairs_trading.ml.meta_labeling import MetaLabeler, build_meta_features, triple_barrier_labels
from pairs_trading.ml.regime_hmm import GaussianHMMRegimeDetector
from pairs_trading.portfolio.regime_gate import (
    RegimeGate,
    RegimeGateConfig,
    build_regime_features,
    identify_mean_reverting_state,
)
from pairs_trading.signals.zscore import (
    apply_momentum_entry_filter,
    generate_signals,
    halflife_calibrated_zscore,
)
from pairs_trading.stats.cointegration import screen_all_pairs
from pairs_trading.stats.ou_process import calibrate_ou_ols


def _optimize_entry_threshold(
    spread: pd.Series,
    ou,
    signal_params: dict,
    bt_config: BacktestConfig | None = None,
    candidates: list[float] | None = None,
) -> float | None:
    """Pick entry threshold with best in-sample spread Sharpe.

    Always returns a threshold (never None) — selection bias is handled
    downstream by ranking pairs on the resulting Sharpe, not by hard-dropping.
    """
    default_entry = signal_params.get("entry_threshold", 2.0)
    candidates = candidates or [1.5, 1.75, 2.0, 2.25, 2.5]
    exit_t = signal_params.get("exit_threshold", 0.5)
    stop_z = signal_params.get("stop_loss_z", 3.5)
    best_t, best_sr = default_entry, -999.0

    z = halflife_calibrated_zscore(
        spread,
        ou,
        scale=signal_params.get("halflife_scale", 3.0),
        min_lookback=signal_params.get("min_lookback", 15),
    )
    for entry in candidates:
        sig = generate_signals(
            z, entry_threshold=entry, exit_threshold=exit_t, stop_loss_z=stop_z,
        )
        pnl = (sig["position"].shift(1) * spread.diff()).dropna()
        if len(pnl) < 30 or pnl.std() == 0:
            continue
        # require at least a handful of trades in-sample
        n_trades_train = int((sig["entry_signal"]).sum())
        if n_trades_train < 3:
            continue
        sr = float(pnl.mean() / pnl.std() * np.sqrt(252))
        if sr > best_sr:
            best_sr = sr
            best_t = entry

    return best_t


def _regime_entry_allow(
    market_index: pd.Series,
    train_end: pd.Timestamp,
    test_index: pd.DatetimeIndex,
    quantile: float = 0.60,
) -> pd.Series:
    """Block entries when benchmark vol exceeds train-period quantile."""
    vol = market_index.pct_change().rolling(21).std()
    cutoff = float(vol.loc[:train_end].dropna().quantile(quantile))
    allow = vol.reindex(test_index).ffill() <= cutoff
    return allow.fillna(True)


def _train_spread_sharpe(spread: pd.Series, sig: pd.DataFrame) -> float:
    pnl = sig["position"].shift(1) * spread.diff()
    pnl = pnl.dropna()
    if len(pnl) < 30 or pnl.std() == 0:
        return -999.0
    return float(pnl.mean() / pnl.std() * np.sqrt(252))


def _apply_meta_filter(
    z: pd.Series,
    spread: pd.Series,
    ou,
    train_spread: pd.Series,
    train_z: pd.Series,
    signal_params: dict,
    entry_t: float,
) -> pd.Series:
    """Train meta-labeler on train window; return entry_allow mask for test."""
    entry_allow = pd.Series(True, index=z.index)
    train_events = train_z.index[(train_z.abs() > entry_t) & train_z.notna()]
    if len(train_events) < 20:
        return entry_allow
    labels = triple_barrier_labels(train_spread, train_events, pt_sl=(1.5, 1.5), max_holding_days=15)
    if labels.empty or labels["label"].abs().sum() == 0:
        return entry_allow

    regime = pd.DataFrame({"regime_0": 1.0}, index=train_spread.index)
    mkt = pd.DataFrame({"spread_vol": train_spread.rolling(21).std()}, index=train_spread.index)
    X_train = build_meta_features(train_spread, train_z, ou.half_life, regime, mkt)
    event_dates = pd.Index(labels["event_date"])
    common = event_dates.intersection(X_train.index)
    if len(common) < 15:
        return entry_allow
    X_train = X_train.loc[common]
    y_train = labels.set_index("event_date")["label"].reindex(X_train.index).fillna(0)
    y_bin = (y_train > 0).astype(int)
    if y_bin.sum() < 3 or (1 - y_bin).sum() < 3:
        return entry_allow

    threshold = signal_params.get("meta_probability_threshold", 0.58)
    ml = MetaLabeler(model_type="random_forest", probability_threshold=threshold)
    ml.fit(X_train, y_bin)

    regime_t = pd.DataFrame({"regime_0": 1.0}, index=spread.index)
    mkt_t = pd.DataFrame({"spread_vol": spread.rolling(21).std()}, index=spread.index)
    X_test = build_meta_features(spread, z, ou.half_life, regime_t, mkt_t)
    probs = ml.predict_proba(X_test)
    for idx in z.index[(z.abs() > entry_t) & z.notna()]:
        if idx in probs.index and probs.loc[idx] < threshold:
            entry_allow.loc[idx] = False
    return entry_allow


def _apply_bocpd_exits(
    sig: pd.DataFrame,
    spread: pd.Series,
    filter_params: dict,
) -> pd.DataFrame:
    """Force exit when BOCPD detects structural break."""
    if not filter_params.get("use_bocpd", False):
        return sig
    hazard = filter_params.get("bocpd_hazard_rate", 0.004)
    exit_t = filter_params.get("bocpd_exit_threshold", 0.85)
    out = sig.copy()
    position = 0
    positions, entries, exits, stops = [], [], [], []
    for dt in out.index:
        row = out.loc[dt]
        entry, exit_sig, stop = bool(row["entry_signal"]), bool(row["exit_signal"]), bool(row["stop_signal"])
        pos = int(row["position"])
        if position != 0 and bocpd_force_exit(spread, dt, hazard_rate=hazard, exit_threshold=exit_t):
            position = 0
            stop = True
            exit_sig = False
            entry = False
        elif pos != 0:
            position = pos
        positions.append(position)
        entries.append(entry)
        exits.append(exit_sig)
        stops.append(stop)
    out["position"] = positions
    out["entry_signal"] = entries
    out["exit_signal"] = exits
    out["stop_signal"] = stops
    return out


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
    """Generate expanding or rolling walk-forward folds."""
    start = pd.Timestamp(start)
    end = pd.Timestamp(end)
    # Use days so fractional years/months work (e.g. 2.5 years)
    train_delta = pd.Timedelta(days=int(round(train_years * 365.25)))
    test_delta = pd.Timedelta(days=int(round(test_months * 30.4375)))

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


def _pair_stability_score(
    panel: pd.DataFrame,
    pair: tuple[str, str],
    window: int = 63,
) -> float:
    """Fast stability proxy: low drift in rolling hedge ratio (OLS beta)."""
    y_sym, x_sym = pair
    if y_sym not in panel.columns or x_sym not in panel.columns:
        return 0.0
    y = np.log(panel[y_sym].astype(float))
    x = np.log(panel[x_sym].astype(float))
    betas = y.rolling(window, min_periods=window).cov(x) / x.rolling(window, min_periods=window).var()
    betas = betas.dropna()
    if len(betas) < 5:
        return 0.0
    drift = float(betas.std() / (betas.mean() + 1e-8))
    return float(max(0.0, 1.0 - drift * 5))


def _select_fold_pairs(
    screening: pd.DataFrame,
    train_panel: pd.DataFrame,
    max_pairs: int,
    stability_window: int,
    coint_params: dict,
) -> list[tuple[str, str]]:
    """Rank pairs by tradability, p-value, and rolling cointegration stability."""
    if screening.empty:
        return []

    use_gate = coint_params.get("use_rolling_stability_gate", False)
    min_pass = coint_params.get("min_stability_pass_rate", 0.55)
    p_thresh = coint_params.get("p_threshold", 0.01)

    # Use raw p-value + half-life sanity to qualify candidates.
    # The downstream in-sample Sharpe ranking does the real selection.
    candidates = screening.copy()
    if "is_tradable" in candidates.columns and candidates["is_tradable"].any():
        candidates = candidates[candidates["is_tradable"]]
    elif "holm_reject" in candidates.columns:
        candidates = candidates[candidates["holm_reject"]]

    raw_p_col = "eg_pvalue"
    half_life_col = "half_life_days" if "half_life_days" in candidates.columns else None

    permissive_mask = candidates[raw_p_col] < p_thresh
    if half_life_col is not None:
        max_hl_cfg = coint_params.get("max_half_life", 60.0)
        permissive_mask &= candidates[half_life_col].between(3, max_hl_cfg)

    if permissive_mask.any():
        candidates = candidates[permissive_mask]
    else:
        fallback = screening.copy()
        if half_life_col is not None:
            hl_ok = fallback[half_life_col].between(3, coint_params.get("max_half_life", 60.0))
            fallback = fallback[hl_ok] if hl_ok.any() else fallback
        sort_col = "rank_score" if "rank_score" in fallback.columns else raw_p_col
        ascending = False if sort_col == "rank_score" else True
        candidates = fallback.sort_values(sort_col, ascending=ascending, na_position="last").head(
            max_pairs * 6
        )

    scores = []
    max_hl = coint_params.get("max_half_life", 60.0)
    win = min(stability_window, 126)
    for _, row in candidates.head(max_pairs * 5).iterrows():
        pair = tuple(row["pair"])
        stability = _pair_stability_score(train_panel, pair, window=win)
        # Do NOT hard-drop on stability — let it weigh the score
        if use_gate and not pair_passes_stability_gate(
            train_panel,
            pair,
            window=coint_params.get("rolling_stability_window", 252),
            min_pass_rate=min_pass,
            p_threshold=p_thresh,
        ):
            continue
        pval = row.get("eg_pvalue_adjusted", row["eg_pvalue"])
        score = -np.log10(max(pval, 1e-12)) + stability * 2
        if np.isfinite(row.get("rank_score", np.nan)):
            score += float(row["rank_score"]) * 10
        if np.isfinite(row.get("half_life_days", np.nan)):
            hl = row["half_life_days"]
            if 5 <= hl <= max_hl:
                score += 1.5
        scores.append((score, pair))

    if not scores:
        adj_col = "eg_pvalue_adjusted" if "eg_pvalue_adjusted" in candidates.columns else "eg_pvalue"
        for _, row in candidates.nsmallest(max_pairs, adj_col).iterrows():
            scores.append((0.0, tuple(row["pair"])))

    scores.sort(reverse=True)
    return [p for _, p in scores[:max_pairs]]


def _dedupe_index(df: pd.DataFrame) -> pd.DataFrame:
    return df[~df.index.duplicated(keep="last")].sort_index()


def compute_fold_metrics(
    panel: pd.DataFrame,
    folds: list[WalkForwardFold],
    config: BacktestConfig,
    coint_params: dict,
    signal_params: dict,
    filter_params: dict,
    prices_open: Optional[pd.DataFrame] = None,
    max_pairs_per_fold: int = 5,
    market_index: Optional[pd.Series] = None,
) -> pd.DataFrame:
    """Evaluate each walk-forward fold independently."""
    from pairs_trading.analytics.metrics import compute_summary_metrics

    rows = []
    for i, fold in enumerate(folds):
        result = run_walkforward(
            panel,
            [fold],
            config,
            coint_params=coint_params,
            signal_params=signal_params,
            filter_params=filter_params,
            prices_open=prices_open,
            max_pairs_per_fold=max_pairs_per_fold,
            market_index=market_index,
        )
        if result.equity_curve.empty:
            rows.append({"fold": i, "sharpe": 0.0, "total_return": 0.0, "n_trades": 0, "pairs": []})
            continue
        rf = pd.Series(0.0, index=result.returns.index)
        m = compute_summary_metrics(result, rf, n_trials=1)
        pairs = result.metadata.get("folds", [{}])[0].get("pairs", [])
        rows.append(
            {
                "fold": i,
                "test_start": fold.test_start,
                "test_end": fold.test_end,
                "sharpe": m["sharpe"],
                "total_return": m["total_return"],
                "n_trades": m["n_trades"],
                "pairs": pairs,
            }
        )
    return pd.DataFrame(rows)


def run_walkforward(
    panel: pd.DataFrame,
    folds: list[WalkForwardFold],
    config: BacktestConfig,
    coint_params: Optional[dict] = None,
    signal_params: Optional[dict] = None,
    filter_params: Optional[dict] = None,
    prices_open: Optional[pd.DataFrame] = None,
    max_pairs_per_fold: int = 3,
    market_index: Optional[pd.Series] = None,
    regime_features: Optional[pd.DataFrame] = None,
    bocpd_probs: Optional[pd.Series] = None,
    walkforward_params: Optional[dict] = None,
) -> BacktestResult:
    """Walk-forward OOS backtest with train-only calibration and regime gating."""
    coint_params = coint_params or {}
    signal_params = signal_params or {}
    filter_params = filter_params or {}
    walkforward_params = walkforward_params or {}

    all_signals: dict[tuple[str, str], pd.DataFrame] = {}
    all_betas: dict[tuple[str, str], pd.Series] = {}
    all_spreads: dict[tuple[str, str], pd.Series] = {}
    fold_meta: list[dict] = []
    fold_metrics_rows: list[dict] = []
    regime_gate_log: list[dict] = []
    all_regime_series: list[pd.DataFrame] = []
    use_momentum = signal_params.get("use_momentum_filter", True)
    oos_max_hl = signal_params.get("oos_max_half_life", coint_params.get("max_half_life", 45.0))
    min_train_trades = walkforward_params.get("min_train_trades", 15)
    use_regime_gate = filter_params.get("use_hmm_regime", False) or filter_params.get(
        "use_bocpd", False
    )

    # Market-level BOCPD on Bank Nifty returns (online — no look-ahead at query time)
    if bocpd_probs is None and market_index is not None:
        mkt_spread = np.log(market_index).diff().cumsum().fillna(0)
        cp = bayesian_online_change_point(
            mkt_spread,
            hazard_rate=filter_params.get("bocpd_hazard_rate", 0.004),
        )
        bocpd_probs = cp["p_change"]

    if regime_features is None and market_index is not None:
        regime_features = build_regime_features(
            market_index,
            market_index.pct_change().fillna(0).cumsum(),
        )

    for fold_idx, fold in enumerate(folds):
        fold_signals: dict[tuple[str, str], pd.DataFrame] = {}
        fold_betas: dict[tuple[str, str], pd.Series] = {}
        fold_spreads: dict[tuple[str, str], pd.Series] = {}
        fold_pairs_added: list[tuple[str, str]] = []
        train_panel = panel.loc[fold.train_start : fold.train_end]
        screening = screen_all_pairs(
            train_panel,
            min_half_life=coint_params.get("min_half_life", 5.0),
            max_half_life=coint_params.get("max_half_life", 200.0),
            p_threshold=coint_params.get("p_threshold", 0.05),
            multiple_testing=coint_params.get("multiple_testing", "holm"),
            min_ic=coint_params.get("min_ic", 0.04),
            min_trades_per_year=coint_params.get(
                "min_expected_trades_per_year", coint_params.get("min_trades_per_year", 8.0)
            ),
            min_ar1=signal_params.get("min_spread_autocorr", 0.65),
            entry_z=signal_params.get("entry_threshold", 2.0),
            exit_z=signal_params.get("exit_threshold", 0.5),
            fast=True,
        )
        fold_pairs = _select_fold_pairs(
            screening,
            train_panel,
            max_pairs=max_pairs_per_fold * 2,
            stability_window=coint_params.get("rolling_stability_window", 252),
            coint_params=coint_params,
        )

        fold_candidates: list[tuple[float, tuple[str, str], float, object, pd.Series, pd.Series]] = []

        for pair in fold_pairs:
            y_sym, x_sym = pair
            train = panel.loc[fold.train_start : fold.train_end, [y_sym, x_sym]].dropna()
            if len(train) < 120:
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
            if ou.half_life > coint_params.get("max_half_life", 45.0):
                continue

            entry_t = _optimize_entry_threshold(spread_train, ou, signal_params, bt_config=config)
            if entry_t is None:
                continue
            train_z = halflife_calibrated_zscore(
                spread_train,
                ou,
                scale=signal_params.get("halflife_scale", 3.0),
                min_lookback=signal_params.get("min_lookback", 15),
            )
            train_sig = generate_signals(
                train_z,
                entry_threshold=entry_t,
                exit_threshold=signal_params.get("exit_threshold", 0.5),
                stop_loss_z=signal_params.get("stop_loss_z", 3.5),
            )
            train_sr = _train_spread_sharpe(spread_train, train_sig)
            min_train_sr = signal_params.get("min_train_sharpe", 0.0)
            # Soft floor: drop only if train Sharpe is materially negative
            if train_sr < min_train_sr:
                continue
            # Need at least a few trades in-sample to consider the pair tradable
            n_train_trades = int(train_sig["entry_signal"].sum())
            if n_train_trades < max(2, min_train_trades // 3):
                continue
            fold_candidates.append((train_sr, pair, entry_t, ou, spread_train, train_z))

        fold_candidates.sort(reverse=True, key=lambda x: x[0])
        selected = fold_candidates[:max_pairs_per_fold]

        if len(selected) == 0:
            import warnings

            warnings.warn(
                f"Fold {fold_idx} ({fold.test_start.date()}→{fold.test_end.date()}): "
                f"no pairs with >= {min_train_trades // 3} IS trades — skipping fold.",
                stacklevel=2,
            )
            fold_meta.append({"fold": fold, "pairs": [], "skipped": True})
            continue

        # Fit HMM on train window only (re-fit per fold — no look-ahead)
        fold_regime_gate: RegimeGate | None = None
        fold_regime_features: pd.DataFrame | None = None
        if use_regime_gate and market_index is not None and regime_features is not None:
            train_feat = regime_features.loc[fold.train_start:fold.train_end].dropna(how="any")
            if len(train_feat) >= 100:
                hmm = GaussianHMMRegimeDetector(
                    n_states=filter_params.get("hmm_n_states", 3),
                    n_init=10,
                )
                try:
                    hmm.fit(train_feat)
                    mr_state = identify_mean_reverting_state(hmm, train_feat)
                    if filter_params.get("hmm_mean_reverting_state") is not None:
                        mr_state = int(filter_params["hmm_mean_reverting_state"])
                    gate_cfg = RegimeGateConfig(
                        min_prob_to_enter=filter_params.get("min_regime_prob_to_enter", 0.60),
                        bocpd_blackout_days=filter_params.get("bocpd_blackout_days", 10),
                        bocpd_change_threshold=filter_params.get(
                            "bocpd_block_threshold", 0.50
                        ),
                        mean_reverting_state=mr_state,
                    )
                    bocpd_fold = bocpd_probs if bocpd_probs is not None else pd.Series(dtype=float)
                    fold_regime_gate = RegimeGate(hmm, bocpd_fold, gate_cfg)
                    fold_regime_features = regime_features.loc[
                        fold.test_start:fold.test_end
                    ].dropna(how="any")
                except (RuntimeError, ValueError, ImportError):
                    fold_regime_gate = None
        if fold_regime_gate is not None and regime_features is not None:
            rs = fold_regime_gate.get_regime_series(
                fold.test_start, fold.test_end, regime_features
            )
            if not rs.empty:
                all_regime_series.append(rs)
        import os as _os
        if _os.environ.get("PAIRS_DEBUG"):
            print(
                f"[fold {fold_idx} {fold.test_start.date()}→{fold.test_end.date()}] "
                f"screened={len(screening)} candidates={len(fold_pairs)} "
                f"qualified={len(fold_candidates)} selected={len(selected)}"
            )

        for train_sr, pair, entry_t, ou, spread_train, train_z in selected:
            y_sym, x_sym = pair
            test = panel.loc[fold.test_start : fold.test_end, [y_sym, x_sym]].dropna()
            if test.empty:
                continue

            full_spread_series = panel.loc[fold.train_start : fold.test_end, [y_sym, x_sym]].dropna()
            log_y_full = np.log(full_spread_series[y_sym])
            log_x_full = np.log(full_spread_series[x_sym])

            train = panel.loc[fold.train_start : fold.train_end, [y_sym, x_sym]].dropna()
            log_y = np.log(train[y_sym])
            log_x = np.log(train[x_sym])
            kf = KalmanHedgeRatio()
            train_state = kf.fit(log_y, log_x)

            # Run Kalman over train+test continuously (state carries over) so the
            # test-period z-score has a warm rolling window. Slice to the test
            # window AFTER computing the z to avoid NaN-only test signals when
            # half-life × scale > test_window_length.
            full_kf = KalmanHedgeRatio()
            if bocpd_probs is not None:
                pre_spread = kalman_spread(log_y_full, log_x_full, full_kf.fit(log_y_full, log_x_full))
                cp_pair = bayesian_online_change_point(
                    pre_spread,
                    hazard_rate=filter_params.get("bocpd_hazard_rate", 0.004),
                )
                full_state = fit_with_regime_awareness(
                    log_y_full,
                    log_x_full,
                    cp_pair["p_change"],
                    reset_threshold=filter_params.get("bocpd_block_threshold", 0.50),
                )
            else:
                full_state = full_kf.fit(log_y_full, log_x_full)
            full_spread = kalman_spread(log_y_full, log_x_full, full_state)
            spread_test = full_spread.loc[fold.test_start:fold.test_end]

            if not oos_half_life_ok(spread_test, max_half_life=oos_max_hl):
                continue

            z_full = halflife_calibrated_zscore(
                full_spread,
                ou,
                scale=signal_params.get("halflife_scale", 3.0),
                min_lookback=signal_params.get("min_lookback", 15),
            )
            z = z_full.loc[fold.test_start:fold.test_end]
            entry_allow = pd.Series(True, index=z.index)
            regime_reasons = pd.Series("allowed", index=z.index, dtype=object)

            if signal_params.get("use_regime_filter", False) and market_index is not None:
                entry_allow &= _regime_entry_allow(
                    market_index,
                    fold.train_end,
                    z.index,
                    quantile=signal_params.get("regime_vol_quantile", 0.60),
                )

            if fold_regime_gate is not None and market_index is not None:
                pair_feat = build_regime_features(
                    market_index.reindex(z.index).ffill(),
                    spread_test,
                    spread_zscore=z,
                )
                if not pair_feat.empty:
                    allow, reasons = fold_regime_gate.entry_allow_series(pair_feat)
                    entry_allow &= allow.reindex(z.index).fillna(True)
                    regime_reasons = reasons.reindex(z.index).fillna("allowed")
                    for dt, reason in reasons.items():
                        if reason != "allowed":
                            regime_gate_log.append(
                                {"fold": fold_idx, "date": dt, "pair": pair, "reason": reason}
                            )
            elif filter_params.get("use_bocpd", False):
                entry_allow &= bocpd_entry_allow(
                    full_spread,
                    fold.train_end,
                    z.index,
                    hazard_rate=filter_params.get("bocpd_hazard_rate", 0.004),
                    block_threshold=filter_params.get("bocpd_block_threshold", 0.75),
                )

            if signal_params.get("use_meta_filter", False):
                entry_allow &= _apply_meta_filter(
                    z, spread_test, ou, spread_train, train_z, signal_params, entry_t
                )

            sig = generate_signals(
                z,
                entry_threshold=entry_t,
                exit_threshold=signal_params.get("exit_threshold", 0.5),
                stop_loss_z=signal_params.get("stop_loss_z", 3.5),
                entry_allow=entry_allow,
            )
            if use_momentum:
                sig = apply_momentum_entry_filter(
                    sig,
                    z,
                    entry_threshold=entry_t,
                    exit_threshold=signal_params.get("exit_threshold", 0.5),
                    stop_loss_z=signal_params.get("stop_loss_z", 3.5),
                )
            sig = _apply_bocpd_exits(sig, spread_test, filter_params)
            sig["zscore"] = z
            sig["regime_filter_reason"] = regime_reasons
            full_beta = pd.Series(full_state.beta[:, 0], index=full_spread_series.index)
            beta = full_beta.loc[fold.test_start:fold.test_end].reindex(test.index).ffill()

            if pair not in all_signals:
                all_signals[pair] = sig
                all_betas[pair] = beta
                all_spreads[pair] = spread_test
            else:
                all_signals[pair] = _dedupe_index(pd.concat([all_signals[pair], sig]))
                all_betas[pair] = _dedupe_index(pd.concat([all_betas[pair], beta]))
                all_spreads[pair] = _dedupe_index(pd.concat([all_spreads[pair], spread_test]))

            fold_signals[pair] = sig
            fold_betas[pair] = beta
            fold_spreads[pair] = spread_test
            fold_pairs_added.append(pair)

        import os as _os2
        if _os2.environ.get("PAIRS_DEBUG"):
            n_entries = sum(int(s["entry_signal"].sum()) for s in fold_signals.values())
            print(
                f"  → fold {fold_idx} kept_pairs={len(fold_pairs_added)} "
                f"total_entries={n_entries}"
            )
        fold_meta.append({"fold": fold, "pairs": fold_pairs_added})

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
    active_syms = sorted({s for p in all_signals for s in p})
    test_prices = panel.loc[test_dates, active_syms].ffill().bfill()

    if config.spread_pnl_mode:
        from pairs_trading.backtest.spread_engine import run_spread_backtest

        config.regime_features = regime_features
        result = run_spread_backtest(all_signals, all_spreads, config)
    else:
        open_px = prices_open.loc[test_dates, active_syms].ffill().bfill() if prices_open is not None else None
        result = run_backtest(
            pair_signals=all_signals,
            pair_betas=all_betas,
            prices=test_prices,
            config=config,
            pair_spreads=all_spreads,
            prices_open=open_px,
        )
    result.metadata["folds"] = fold_meta
    result.metadata["mode"] = "walkforward_oos"
    result.metadata["n_pairs"] = len(all_signals)
    result.metadata["regime_gate_log"] = regime_gate_log
    if bocpd_probs is not None and len(test_dates):
        result.metadata["bocpd_probs"] = bocpd_probs.loc[test_dates[0] : test_dates[-1]]
    if all_regime_series:
        regime_df = pd.concat(all_regime_series).sort_index()
        result.metadata["regime_series"] = regime_df[
            ~regime_df.index.duplicated(keep="last")
        ]
    result.metadata["pair_spreads"] = all_spreads

    from pairs_trading.analytics.metrics import compute_summary_metrics, sharpe_ratio

    for fold_idx, fold in enumerate(folds):
        chunk_eq = result.equity_curve.loc[fold.test_start:fold.test_end]
        if chunk_eq.empty or len(chunk_eq) < 5:
            continue
        chunk_ret = chunk_eq.pct_change().fillna(0)
        rf = pd.Series(0.0, index=chunk_ret.index)
        fold_metrics_rows.append(
            {
                "fold": fold_idx,
                "test_start": fold.test_start,
                "test_end": fold.test_end,
                "sharpe": sharpe_ratio(chunk_ret, rf),
                "total_return": float(chunk_eq.iloc[-1] / chunk_eq.iloc[0] - 1),
                "n_trades": int(
                    result.trades[
                        (pd.to_datetime(result.trades["entry_date"]) >= fold.test_start)
                        & (pd.to_datetime(result.trades["exit_date"]) <= fold.test_end)
                    ].shape[0]
                ) if not result.trades.empty else 0,
                "pairs": fold_meta[fold_idx]["pairs"] if fold_idx < len(fold_meta) else [],
            }
        )
    result.metadata["fold_metrics"] = fold_metrics_rows
    return result
