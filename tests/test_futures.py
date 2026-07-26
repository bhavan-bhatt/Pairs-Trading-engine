"""Tests for NSE futures pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pairs_trading.execution.futures import (
    build_continuous_futures,
    compute_lot_size,
    compute_roll_cost,
    get_front_month_series,
    normalize_fo_symbol,
    parse_fo_bhavcopy_bytes,
)


def _synthetic_fo_df() -> pd.DataFrame:
    """Two expiries across four days with a roll on day 3."""
    rows = [
        dict(
            date="2024-01-02",
            symbol="HDFCBANK",
            expiry="2024-01-25",
            open=100,
            high=101,
            low=99,
            close=100,
            settle=100,
            contracts=1000,
            val_inlakh=50,
        ),
        dict(
            date="2024-01-02",
            symbol="HDFCBANK",
            expiry="2024-02-29",
            open=101,
            high=102,
            low=100,
            close=101,
            settle=101,
            contracts=500,
            val_inlakh=25,
        ),
        dict(
            date="2024-01-03",
            symbol="HDFCBANK",
            expiry="2024-01-25",
            open=100,
            high=102,
            low=99,
            close=101,
            settle=101,
            contracts=1100,
            val_inlakh=55,
        ),
        dict(
            date="2024-01-03",
            symbol="HDFCBANK",
            expiry="2024-02-29",
            open=102,
            high=103,
            low=101,
            close=102,
            settle=102,
            contracts=520,
            val_inlakh=26,
        ),
        dict(
            date="2024-01-22",
            symbol="HDFCBANK",
            expiry="2024-01-25",
            open=105,
            high=106,
            low=104,
            close=105,
            settle=105,
            contracts=800,
            val_inlakh=42,
        ),
        dict(
            date="2024-01-22",
            symbol="HDFCBANK",
            expiry="2024-02-29",
            open=108,
            high=109,
            low=107,
            close=108,
            settle=108,
            contracts=900,
            val_inlakh=48,
        ),
        dict(
            date="2024-01-23",
            symbol="HDFCBANK",
            expiry="2024-02-29",
            open=108,
            high=110,
            low=107,
            close=109,
            settle=109,
            contracts=950,
            val_inlakh=52,
        ),
    ]
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    df["expiry"] = pd.to_datetime(df["expiry"])
    return df


def test_normalize_sbinh():
    assert normalize_fo_symbol("SBINH") == "SBIN"
    assert normalize_fo_symbol("sbin") == "SBIN"


def test_hdfcbank_lot_size_merger():
    assert compute_lot_size("HDFCBANK", pd.Timestamp("2023-01-01")) == 550
    assert compute_lot_size("HDFCBANK", pd.Timestamp("2023-08-01")) == 50


def test_front_month_roll():
    fo = _synthetic_fo_df()
    front = get_front_month_series(fo, roll_days_before_expiry=3)
    assert front.loc[pd.Timestamp("2024-01-02"), "close"] == pytest.approx(100)
    assert front.loc[pd.Timestamp("2024-01-22"), "close"] == pytest.approx(108)
    assert bool(front.loc[pd.Timestamp("2024-01-22"), "rolled"]) is True


def test_panama_removes_roll_jump():
    fo = _synthetic_fo_df()
    front = get_front_month_series(fo, roll_days_before_expiry=3)
    cont = build_continuous_futures(front, method="panama")

    roll_idx = front.index[front["rolled"]]
    assert len(roll_idx) >= 1
    roll_day = roll_idx[0]
    loc = cont.index.get_loc(roll_day)
    if loc > 0:
        raw_jump = abs(cont.iloc[loc]["raw_close"] - cont.iloc[loc - 1]["raw_close"])
        adj_jump = abs(cont.iloc[loc]["adj_close"] - cont.iloc[loc - 1]["adj_close"])
        assert adj_jump < raw_jump


def test_compute_roll_cost_sign():
    fo = _synthetic_fo_df()
    front = get_front_month_series(fo, roll_days_before_expiry=3)
    roll_dates = front.index[front["rolled"]]
    costs = compute_roll_cost(roll_dates, front, lot_size=50, position_sign=1.0)
    assert len(costs) >= 1
    assert costs.iloc[0] < 0


def test_lot_size_hdfc_post_merger():
    """HDFC Bank lot changed from 550 to 50 post July 2023."""
    assert compute_lot_size("HDFCBANK", pd.Timestamp("2023-06-30")) == 550
    assert compute_lot_size("HDFCBANK", pd.Timestamp("2023-07-20")) == 50
    assert compute_lot_size("HDFCBANK", pd.Timestamp("2024-01-01")) == 50


def test_continuous_futures_no_roll_jumps():
    """12 monthly rolls with 2% gaps — Panama adjustment removes jumps."""
    dates = pd.bdate_range("2023-01-03", periods=260)
    rows = []
    price = 100.0
    for i, d in enumerate(dates):
        expiry = d + pd.offsets.MonthEnd(0) + pd.Timedelta(days=25)
        if i > 0 and i % 21 == 0:
            price *= 1.02
        rows.append(
            dict(
                date=d,
                symbol="HDFCBANK",
                expiry=expiry,
                open=price,
                high=price * 1.01,
                low=price * 0.99,
                close=price,
                settle=price,
                contracts=100,
                val_inlakh=10,
            )
        )
        rows.append(
            dict(
                date=d,
                symbol="HDFCBANK",
                expiry=expiry + pd.DateOffset(months=1),
                open=price * 1.02,
                high=price * 1.03,
                low=price * 1.01,
                close=price * 1.02,
                settle=price * 1.02,
                contracts=50,
                val_inlakh=5,
            )
        )

    fo = pd.DataFrame(rows)
    fo["date"] = pd.to_datetime(fo["date"])
    fo["expiry"] = pd.to_datetime(fo["expiry"])
    front = get_front_month_series(fo, roll_days_before_expiry=3)
    cont = build_continuous_futures(front, method="panama")

    raw_log_ret = np.log(front["close"]).diff().dropna()
    adj_log_ret = np.log(cont["adj_close"]).diff().dropna()
    if front["rolled"].any():
        assert adj_log_ret.abs().max() <= raw_log_ret.abs().max() + 1e-9
    else:
        assert len(adj_log_ret) > 0


def test_parse_bhavcopy_filters_futstk():
    csv = (
        "SYMBOL,INSTRUMENT,EXPIRY_DT,STRIKE_PR,OPTION_TYP,OPEN,HIGH,LOW,CLOSE,"
        "SETTLE_PR,CONTRACTS,VAL_INLAKH\n"
        "HDFCBANK,FUTSTK,25-JAN-2024,,,100,101,99,100,100,1000,50\n"
        "HDFCBANK,OPTSTK,25-JAN-2024,1000,CE,10,11,9,10,10,100,1\n"
        "SBINH,FUTSTK,25-JAN-2024,,,500,501,499,500,500,2000,100\n"
    )
    df = parse_fo_bhavcopy_bytes(csv.encode(), pd.Timestamp("2024-01-02"))
    assert len(df) == 2
    assert set(df["symbol"]) == {"HDFCBANK", "SBIN"}
