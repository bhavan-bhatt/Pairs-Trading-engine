"""Stationarity tests and Hurst exponent."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss


@dataclass
class StationarityResult:
    statistic: float
    pvalue: float
    critical_values: dict[str, float]
    is_stationary: bool  # at 5% level


def adf_test(series: pd.Series, max_lag: Optional[int] = None) -> StationarityResult:
    """
    Augmented Dickey-Fuller test (H0: unit root).
    Use AIC for lag selection if max_lag is None.
    Wrap statsmodels.tsa.stattools.adfuller — but return a typed dataclass.
    """
    clean = series.dropna().astype(float)
    if len(clean) < 10:
        return StationarityResult(
            statistic=np.nan,
            pvalue=1.0,
            critical_values={},
            is_stationary=False,
        )

    kwargs = {"autolag": "AIC"}
    if max_lag is not None:
        kwargs = {"maxlag": max_lag, "autolag": None}

    stat, pvalue, _, _, crit, _ = adfuller(clean, **kwargs)
    crit_dict = {f"{k}%": v for k, v in crit.items()}
    return StationarityResult(
        statistic=float(stat),
        pvalue=float(pvalue),
        critical_values=crit_dict,
        is_stationary=pvalue < 0.05,
    )


def kpss_test(series: pd.Series) -> StationarityResult:
    """
    KPSS test (H0: stationary) — opposite null to ADF.
    Use BOTH ADF and KPSS; only conclude stationarity if ADF rejects AND KPSS fails to reject.
    This avoids the well-known low-power issues of ADF alone.
    """
    clean = series.dropna().astype(float)
    if len(clean) < 10:
        return StationarityResult(
            statistic=np.nan,
            pvalue=0.0,
            critical_values={},
            is_stationary=False,
        )

    stat, pvalue, _, crit = kpss(clean, regression="c", nlags="auto")
    crit_dict = {f"{k}%": v for k, v in crit.items()}
    # KPSS: fail to reject H0 (stationary) when pvalue > 0.05
    return StationarityResult(
        statistic=float(stat),
        pvalue=float(pvalue),
        critical_values=crit_dict,
        is_stationary=pvalue > 0.05,
    )


def is_stationary_consensus(series: pd.Series) -> bool:
    """ADF rejects unit root AND KPSS fails to reject stationarity."""
    adf = adf_test(series)
    kpss = kpss_test(series)
    return adf.is_stationary and kpss.is_stationary


def hurst_exponent(series: pd.Series, max_lag: int = 100) -> float:
    """
    R/S analysis Hurst exponent via variance of lagged differences.
    H < 0.5 → mean-reverting (good for pairs trading)
    H = 0.5 → random walk
    H > 0.5 → trending
    """
    clean = series.dropna().values.astype(float)
    n = len(clean)
    if n < 20:
        return 0.5

    lags = range(2, min(max_lag, n // 2))
    tau = []
    lag_vals = []
    for lag in lags:
        diff = clean[lag:] - clean[:-lag]
        std = np.std(diff, ddof=1)
        if std > 0:
            tau.append(np.log(std))
            lag_vals.append(np.log(lag))

    if len(lag_vals) < 2:
        return 0.5

    slope, _ = np.polyfit(lag_vals, tau, 1)
    return float(slope)
