"""Cointegration testing and pair screening."""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations
from typing import Literal

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.stattools import coint
from statsmodels.tsa.vector_ar.vecm import coint_johansen

from pairs_trading.stats.ou_process import OUParams, calibrate_ou_mle, calibrate_ou_ols
from pairs_trading.stats.stationarity import adf_test, hurst_exponent


@dataclass
class CointegrationResult:
    pair: tuple[str, str]
    eg_pvalue: float
    johansen_trace_stat: float
    johansen_trace_crit_95: float
    hedge_ratio_ols: float
    intercept_ols: float
    residual_adf_pvalue: float
    half_life_days: float
    hurst: float
    n_obs: int
    is_tradable: bool


def engle_granger_test(y: pd.Series, x: pd.Series) -> tuple[float, float, float]:
    """
    Two-step Engle-Granger.
    Step 1: OLS regress y on x to get β and residuals e_t = y_t - β*x_t - α
    Step 2: ADF test on e_t.
    Return: (eg_pvalue, hedge_ratio, intercept).

    Note: result is asymmetric in y, x — always test both orderings and keep the better one.
    """
    aligned = pd.concat([y, x], axis=1).dropna()
    if len(aligned) < 30:
        return 1.0, np.nan, np.nan

    y_clean = aligned.iloc[:, 0]
    x_clean = aligned.iloc[:, 1]

    _, pvalue, _ = coint(y_clean, x_clean)
    x_const = sm.add_constant(x_clean)
    model = sm.OLS(y_clean, x_const).fit()
    intercept = float(model.params.iloc[0])
    hedge_ratio = float(model.params.iloc[1])

    return float(pvalue), hedge_ratio, intercept


def _best_engle_granger(y: pd.Series, x: pd.Series) -> tuple[float, float, float, str, str]:
    """Test both orderings; return lower p-value and associated params."""
    p1, b1, a1 = engle_granger_test(y, x)
    p2, b2, a2 = engle_granger_test(x, y)

    sym_y, sym_x = y.name or "y", x.name or "x"
    if p1 <= p2:
        return p1, b1, a1, sym_y, sym_x
    return p2, 1.0 / b2 if b2 != 0 else np.nan, -a2 / b2 if b2 != 0 else np.nan, sym_x, sym_y


def johansen_test(
    df: pd.DataFrame, det_order: int = 0, k_ar_diff: int = 1
) -> dict:
    """
    Johansen cointegration test on a 2+-variable system.
    Use det_order=0 (no deterministic trend) for log-prices.
    Return dict with trace_stat, max_eig_stat, critical values, eigenvectors.
    The first eigenvector gives a cointegrating vector (an alternative to OLS β).
    """
    clean = df.dropna()
    if len(clean) < 30:
        return {
            "trace_stat": np.nan,
            "max_eig_stat": np.nan,
            "trace_crit_95": np.nan,
            "eigenvectors": None,
        }

    result = coint_johansen(clean, det_order, k_ar_diff)
    return {
        "trace_stat": float(result.lr1[0]),
        "max_eig_stat": float(result.lr2[0]),
        "trace_crit_95": float(result.cvt[0, 1]),
        "max_eig_crit_95": float(result.cvm[0, 1]),
        "eigenvectors": result.evec,
    }


def _compute_spread(
    y: pd.Series, x: pd.Series, hedge_ratio: float, intercept: float
) -> pd.Series:
    return y - hedge_ratio * x - intercept


def apply_holm_correction(
    pvalues: pd.Series,
    alpha: float = 0.05,
) -> pd.Series:
    """
    Apply Holm step-down correction to Engle-Granger p-values across all pairs.

    Returns boolean Series: True = reject H0 (cointegrated) after Holm correction.
    """
    if pvalues.empty:
        return pd.Series(dtype=bool)
    clean = pvalues.astype(float).fillna(1.0)
    _, adjusted, _, _ = multipletests(clean.values, alpha=alpha, method="holm")
    return pd.Series(adjusted < alpha, index=pvalues.index)


def apply_bh_correction(pvalues: pd.Series, alpha: float = 0.05) -> pd.Series:
    """Benjamini-Hochberg FDR correction — secondary, more lenient screen."""
    if pvalues.empty:
        return pd.Series(dtype=float)
    clean = pvalues.astype(float).fillna(1.0)
    _, adjusted, _, _ = multipletests(clean.values, alpha=alpha, method="fdr_bh")
    return pd.Series(adjusted, index=pvalues.index)


def compute_spread_ic(
    spread: pd.Series,
    forward_days: int = 5,
) -> float:
    """
    Information coefficient: rank correlation of spread with its future mean-reversion.

    IC = rank_corr(spread[t], -spread[t+forward_days])
    Positive IC => high spread today predicts lower spread later (mean-reverting).
    """
    clean = spread.dropna().astype(float)
    if len(clean) < forward_days + 30:
        return float("nan")

    current = clean.iloc[:-forward_days]
    future = -clean.shift(-forward_days).iloc[:-forward_days]
    aligned = pd.concat([current, future], axis=1).dropna()
    if len(aligned) < 30:
        return float("nan")

    ic, _ = spearmanr(aligned.iloc[:, 0].rank(), aligned.iloc[:, 1].rank())
    return float(ic) if np.isfinite(ic) else float("nan")


def estimate_min_holding_days(
    spread: pd.Series,
    ou_params: OUParams,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
) -> float:
    """
    Approximate average holding period in days.

    holding_days ≈ half_life × ln(entry_z / exit_z)
    For entry=2σ, exit=0.5σ: factor ≈ ln(4) ≈ 1.39
    """
    _ = spread  # reserved for path-dependent holding estimates
    if not np.isfinite(ou_params.half_life) or ou_params.half_life <= 0:
        return float("inf")
    if exit_z <= 0 or entry_z <= exit_z:
        return float("inf")
    factor = math.log(entry_z / exit_z)
    return float(factor * ou_params.half_life)


def expected_trades_per_year(
    ou_params: OUParams,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
) -> float:
    """Expected round-trips per year from OU half-life and entry/exit bands."""
    holding = estimate_min_holding_days(
        pd.Series(dtype=float), ou_params, entry_z=entry_z, exit_z=exit_z
    )
    if not np.isfinite(holding) or holding <= 0:
        return 0.0
    return float(252.0 / holding)


def spread_autocorrelation_filter(
    spread: pd.Series,
    min_ar1: float = 0.65,
) -> bool:
    """
    AR(1) pre-filter: spread[t] = a + b × spread[t-1] + ε.

    Mean reversion requires 0 < b < 1.  Higher b => slower but tradable reversion.
    """
    clean = spread.dropna().astype(float)
    if len(clean) < 30:
        return False

    x_lag = clean.shift(1).iloc[1:]
    x = clean.iloc[1:]
    aligned = pd.concat([x, x_lag], axis=1).dropna()
    if len(aligned) < 20:
        return False

    y_vals = aligned.iloc[:, 0].values
    x_vals = aligned.iloc[:, 1].values
    var_x = np.var(x_vals, ddof=1)
    if var_x == 0:
        return False
    b = float(np.cov(y_vals, x_vals, ddof=1)[0, 1] / var_x)
    return 0.0 < b < 1.0 and b >= min_ar1


def _holm_adjust(pvalues: list[float]) -> list[float]:
    _, adjusted, _, _ = multipletests(pvalues, method="holm")
    return adjusted.tolist()


def _bonferroni_adjust(pvalues: list[float]) -> list[float]:
    _, adjusted, _, _ = multipletests(pvalues, method="bonferroni")
    return adjusted.tolist()


def screen_all_pairs(
    panel: pd.DataFrame,
    min_half_life: float = 5.0,
    max_half_life: float = 200.0,
    p_threshold: float = 0.05,
    multiple_testing: Literal["holm", "bonferroni", "none"] = "holm",
    min_ic: float = 0.04,
    min_trades_per_year: float = 8.0,
    min_ar1: float = 0.65,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
    fast: bool = False,
) -> pd.DataFrame:
    """
    Screen all symbol pairs with Holm-corrected Engle-Granger tests.

    Pipeline per pair:
      1. Engle-Granger (both orderings)
      2. Holm / Bonferroni correction across all pairs
      3. For Holm passes: AR(1) pre-filter, OU MLE, Hurst, IC, trade frequency
      4. Rank by IC × (1 / half_life)
    """
    log_panel = np.log(panel.astype(float))
    symbols = list(log_panel.columns)
    raw_results: list[dict] = []

    for sym_a, sym_b in combinations(symbols, 2):
        y = log_panel[sym_a]
        x = log_panel[sym_b]

        eg_p, hedge, intercept, dep, ind = _best_engle_granger(y, x)
        y_dep = log_panel[dep]
        x_ind = log_panel[ind]

        spread = _compute_spread(y_dep, x_ind, hedge, intercept)
        adf = adf_test(spread)
        hurst = hurst_exponent(spread)

        half_life = np.nan
        ic = float("nan")
        trades_py = float("nan")
        expected_holding = float("nan")
        ar1_ok = False
        ou = None

        joh = (
            {"trace_stat": np.nan, "trace_crit_95": np.nan}
            if fast
            else johansen_test(log_panel[[dep, ind]])
        )

        raw_results.append(
            {
                "pair": (dep, ind),
                "eg_pvalue": eg_p,
                "johansen_trace_stat": joh["trace_stat"],
                "johansen_trace_crit_95": joh["trace_crit_95"],
                "hedge_ratio_ols": hedge,
                "intercept_ols": intercept,
                "residual_adf_pvalue": adf.pvalue,
                "half_life_days": half_life,
                "hurst": hurst,
                "n_obs": int(spread.dropna().shape[0]),
                "ic": ic,
                "expected_trades_per_year": trades_py,
                "expected_holding_days": expected_holding,
                "ar1_pass": ar1_ok,
                "_spread": spread,
                "_ou": ou,
            }
        )

    pval_series = pd.Series([r["eg_pvalue"] for r in raw_results])
    if multiple_testing == "holm":
        holm_reject = apply_holm_correction(pval_series, alpha=p_threshold)
        adjusted = _holm_adjust(pval_series.tolist())
        bh_pvalues = apply_bh_correction(pval_series).tolist()
    elif multiple_testing == "bonferroni":
        adjusted = _bonferroni_adjust(pval_series.tolist())
        holm_reject = pd.Series([a < p_threshold for a in adjusted])
        bh_pvalues = apply_bh_correction(pval_series).tolist()
    else:
        adjusted = pval_series.tolist()
        holm_reject = pd.Series([p < p_threshold for p in adjusted])
        bh_pvalues = pval_series.tolist()

    rows = []
    for idx, (r, adj_p, holm_ok, bh_p) in enumerate(
        zip(raw_results, adjusted, holm_reject, bh_pvalues)
    ):
        spread = r.pop("_spread")
        r.pop("_ou", None)

        if holm_ok:
            ar1_ok = spread_autocorrelation_filter(spread, min_ar1=min_ar1)
            r["ar1_pass"] = ar1_ok
            if ar1_ok:
                try:
                    ou = calibrate_ou_mle(spread)
                except Exception:
                    try:
                        ou = calibrate_ou_ols(spread)
                    except Exception:
                        ou = None

                if ou is not None:
                    r["half_life_days"] = ou.half_life
                    r["ic"] = compute_spread_ic(spread)
                    r["expected_holding_days"] = estimate_min_holding_days(
                        spread, ou, entry_z=entry_z, exit_z=exit_z
                    )
                    r["expected_trades_per_year"] = expected_trades_per_year(
                        ou, entry_z=entry_z, exit_z=exit_z
                    )

        hl = r.get("half_life_days", np.nan)
        ic_val = r.get("ic", np.nan)
        trades_py = r.get("expected_trades_per_year", np.nan)

        tradable = (
            bool(holm_ok)
            and r.get("ar1_pass", False)
            and np.isfinite(hl)
            and min_half_life <= hl <= max_half_life
            and r["hurst"] < 0.5
            and r["residual_adf_pvalue"] < p_threshold
            and np.isfinite(ic_val)
            and ic_val >= min_ic
            and np.isfinite(trades_py)
            and trades_py >= min_trades_per_year
        )

        rank_score = float("nan")
        if np.isfinite(ic_val) and np.isfinite(hl) and hl > 0:
            rank_score = ic_val * (1.0 / hl)

        rows.append(
            {
                **r,
                "eg_pvalue_adjusted": adj_p,
                "holm_pvalue": adj_p,
                "holm_reject": bool(holm_ok),
                "bh_pvalue": bh_p,
                "is_tradable": tradable,
                "rank_score": rank_score,
            }
        )

    df = pd.DataFrame(rows)
    sort_cols = ["is_tradable", "rank_score", "eg_pvalue_adjusted"]
    df = df.sort_values(sort_cols, ascending=[False, False, True]).reset_index(drop=True)
    return df


def rolling_cointegration_stability(
    y: pd.Series, x: pd.Series, window: int = 252
) -> pd.DataFrame:
    """
    Roll the Engle-Granger test forward 1Y at a time.
    A pair that is cointegrated in only 1 sub-period is suspect.
    Returns DataFrame of [date, pvalue, hedge_ratio, half_life].
    """
    aligned = pd.concat([y, x], axis=1).dropna()
    aligned.columns = ["y", "x"]
    records = []

    for end_idx in range(window, len(aligned) + 1):
        window_df = aligned.iloc[end_idx - window : end_idx]
        pval, hedge, intercept = engle_granger_test(window_df["y"], window_df["x"])
        spread = window_df["y"] - hedge * window_df["x"] - intercept
        half_life = np.nan
        try:
            ou = calibrate_ou_ols(spread)
            half_life = ou.half_life
        except Exception:
            pass

        records.append(
            {
                "date": aligned.index[end_idx - 1],
                "pvalue": pval,
                "hedge_ratio": hedge,
                "half_life": half_life,
            }
        )

    return pd.DataFrame(records)
