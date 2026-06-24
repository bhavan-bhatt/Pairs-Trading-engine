"""Tests for data layer."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pairs_trading.data.corporate_actions import (
    apply_dividend_adjustment,
    apply_split_adjustment,
)
from pairs_trading.data.validator import (
    check_no_lookahead,
    detect_outliers,
    report_missing_days,
)


def test_apply_split_adjustment():
    idx = pd.bdate_range("2020-01-01", periods=10)
    prices = pd.Series([100.0] * 10, index=idx)
    splits = pd.DataFrame({"ex_date": ["2020-01-06"], "ratio": [2.0]})
    adjusted = apply_split_adjustment(prices, splits)
    assert adjusted.iloc[0] == 50.0
    assert adjusted.iloc[-1] == 100.0


def test_apply_dividend_adjustment():
    idx = pd.bdate_range("2020-01-01", periods=5)
    prices = pd.Series([100.0, 101.0, 102.0, 103.0, 104.0], index=idx)
    dividends = pd.DataFrame({"ex_date": ["2020-01-04"], "dividend": [2.0]})
    adjusted = apply_dividend_adjustment(prices, dividends)
    assert adjusted.iloc[0] < 100.0
    assert adjusted.iloc[-1] == 104.0


def test_check_no_lookahead():
    idx = pd.bdate_range("2020-01-01", periods=5)
    df = pd.DataFrame({"value": range(5)}, index=idx)
    assert check_no_lookahead(df, pd.Timestamp("2020-01-07"))
    assert not check_no_lookahead(df, pd.Timestamp("2020-01-03"))


def test_detect_outliers_flags_spike():
    prices = pd.Series([100.0] * 20 + [200.0] + [100.0] * 20)
    outliers = detect_outliers(prices, n_sigma=3.0)
    assert outliers.iloc[20]


def test_report_missing_days():
    calendar = pd.bdate_range("2020-01-01", periods=5)
    df = pd.DataFrame(
        {
            "date": calendar[:4].tolist() + calendar[:4].tolist(),
            "symbol": ["A"] * 4 + ["B"] * 4,
            "close": [1.0] * 8,
        }
    )
    report = report_missing_days(df, calendar)
    assert len(report) == 2
    assert report.loc[report["symbol"] == "A", "missing_days"].iloc[0] == 1
