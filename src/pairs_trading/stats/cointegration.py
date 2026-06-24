"""Cointegration testing and pair screening."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Literal

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.stattools import coint
from statsmodels.tsa.vector_ar.vecm import coint_johansen

from pairs_trading.stats.ou_process import calibrate_ou_ols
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


def _holm_adjust(pvalues: list[float]) -> list[float]:
    _, adjusted, _, _ = multipletests(pvalues, method="holm")
    return adjusted.tolist()


def _bonferroni_adjust(pvalues: list[float]) -> list[float]:
    _, adjusted, _, _ = multipletests(pvalues, method="bonferroni")
    return adjusted.tolist()


def screen_all_pairs(
    panel: pd.DataFrame,
    min_half_life: float = 5.0,
    max_half_life: float = 60.0,
    p_threshold: float = 0.05,
    multiple_testing: Literal["holm", "bonferroni", "none"] = "holm",
    fast: bool = False,
) -> pd.DataFrame:
    """
    For every (i, j) pair with i < j in panel.columns:
      1. Run engle_granger_test on log(price_i), log(price_j)
      2. If pvalue < threshold, compute residuals, calibrate OU half-life
      3. Filter by half-life window (too short = noise, too long = capital-inefficient)
      4. Compute Hurst on residuals (should be < 0.5)
    Return a ranked DataFrame of CointegrationResult rows.
    Use Bonferroni or Holm correction on p-values given multiple testing (66 pairs).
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
        try:
            ou = calibrate_ou_ols(spread)
            half_life = ou.half_life
        except Exception:
            pass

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
            }
        )

    pvals = [r["eg_pvalue"] for r in raw_results]
    if multiple_testing == "holm":
        adjusted = _holm_adjust(pvals)
    elif multiple_testing == "bonferroni":
        adjusted = _bonferroni_adjust(pvals)
    else:
        adjusted = pvals

    rows = []
    for r, adj_p in zip(raw_results, adjusted):
        hl = r["half_life_days"]
        tradable = (
            adj_p < p_threshold
            and min_half_life <= hl <= max_half_life
            and r["hurst"] < 0.5
            and r["residual_adf_pvalue"] < p_threshold
        )
        rows.append(
            {
                **r,
                "eg_pvalue_adjusted": adj_p,
                "is_tradable": tradable,
            }
        )

    df = pd.DataFrame(rows)
    df = df.sort_values("eg_pvalue_adjusted").reset_index(drop=True)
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
