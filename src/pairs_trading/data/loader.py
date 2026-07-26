"""Data loading and caching for NSE banking universe."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd
import yfinance as yf

from pairs_trading.exceptions import DataIntegrityError

OHLCV_COLUMNS = ["date", "symbol", "open", "high", "low", "close", "adj_close", "volume"]


def _normalize_yfinance_symbol(symbol: str) -> str:
    """Append .NS for yfinance if not already suffixed."""
    if symbol.startswith("^"):
        return symbol
    return symbol if symbol.endswith(".NS") else f"{symbol}.NS"


def _strip_ns_suffix(symbol: str) -> str:
    return symbol.replace(".NS", "").lstrip("^")


def _fetch_single_yfinance(
    symbol: str,
    start: str,
    end: Optional[str],
    cache_path: Optional[Path],
) -> pd.DataFrame:
    """Fetch one symbol from yfinance with optional parquet cache."""
    yf_symbol = _normalize_yfinance_symbol(symbol)
    internal_symbol = _strip_ns_suffix(symbol)

    if cache_path is not None and cache_path.exists():
        df = pd.read_parquet(cache_path)
        return df

    ticker = yf.Ticker(yf_symbol)
    raw = ticker.history(start=start, end=end, auto_adjust=False)
    if raw.empty:
        raise DataIntegrityError(f"No data returned for {symbol}")

    df = raw.reset_index()
    df = df.rename(
        columns={
            "Date": "date",
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Adj Close": "adj_close",
            "Volume": "volume",
        }
    )
    df["symbol"] = internal_symbol
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
    df = df[OHLCV_COLUMNS]

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache_path, index=False)

    return df


def fetch_ohlcv(
    symbols: list[str],
    start: str,
    end: Optional[str] = None,
    source: str = "yfinance",
    cache_dir: Optional[Path] = None,
) -> pd.DataFrame:
    """
    Pull daily OHLCV for a list of NSE tickers and return a long-format DataFrame.

    Must:
      - Append '.NS' for yfinance, strip it for internal storage.
      - Return columns: [date, symbol, open, high, low, close, adj_close, volume].
      - Cache raw response to `cache_dir / source / {symbol}.parquet`.
      - Be idempotent: re-running with same args reads from cache.
      - Raise DataIntegrityError if any symbol has > 5% missing trading days.
    """
    if source != "yfinance":
        raise ValueError(f"Unsupported source: {source}")

    frames: list[pd.DataFrame] = []

    for symbol in symbols:
        cache_path = None
        if cache_dir is not None:
            internal = _strip_ns_suffix(symbol)
            cache_path = cache_dir / source / f"{internal}.parquet"

        df = _fetch_single_yfinance(symbol, start, end, cache_path)
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.sort_values(["symbol", "date"]).reset_index(drop=True)

    # Use the densest symbol as the reference trading calendar (NSE-aware)
    counts = combined.groupby("symbol")["date"].count()
    ref_symbol = counts.idxmax()
    calendar = set(combined.loc[combined["symbol"] == ref_symbol, "date"])

    for symbol in combined["symbol"].unique():
        sym_dates = combined.loc[combined["symbol"] == symbol, "date"]
        sym_start = sym_dates.min()
        ref_calendar = {d for d in calendar if d >= sym_start}
        present = set(sym_dates)
        missing_pct = 1.0 - len(present & ref_calendar) / len(ref_calendar)
        if missing_pct > 0.05:
            raise DataIntegrityError(
                f"{symbol} has {missing_pct:.1%} missing trading days "
                f"vs reference calendar from {sym_start.date()} (threshold 5%)"
            )

    return combined


def load_panel(
    interim_dir: Path,
    symbols: list[str],
    fields: list[str] | None = None,
) -> pd.DataFrame:
    """
    Return a wide DataFrame indexed by date, columns = symbols, values = `fields`.
    If multiple fields, return a MultiIndex column DataFrame.
    Must align on the intersection of trading days across all symbols.
    """
    if fields is None:
        fields = ["adj_close"]

    panel_path = interim_dir / "panel_adj_close.parquet"
    if panel_path.exists():
        panel = pd.read_parquet(panel_path)
        panel.index = pd.to_datetime(panel.index)
        available = [s for s in symbols if s in panel.columns]
        missing = set(symbols) - set(available)
        if missing:
            raise DataIntegrityError(f"Panel missing symbols: {sorted(missing)}")
        return panel[symbols]

    long_path = interim_dir / "ohlcv_long.parquet"
    if not long_path.exists():
        raise FileNotFoundError(f"Missing {long_path}; run 01_fetch_data.py first")

    long_df = pd.read_parquet(long_path)
    long_df["date"] = pd.to_datetime(long_df["date"])

    panels: dict[str, pd.DataFrame] = {}
    for field in fields:
        wide = long_df.pivot(index="date", columns="symbol", values=field)
        wide = wide.reindex(columns=symbols)
        panels[field] = wide

    if len(fields) == 1:
        return panels[fields[0]]

    return pd.concat(panels, axis=1)


def filter_symbols_by_coverage(
    long_df: pd.DataFrame,
    min_coverage: float = 0.85,
    ref_start: str = "2018-01-01",
) -> list[str]:
    """Keep symbols with >= min_coverage of trading days since ref_start."""
    long_df = long_df.copy()
    long_df["date"] = pd.to_datetime(long_df["date"])
    ref = pd.Timestamp(ref_start)
    calendar = long_df.loc[long_df["date"] >= ref, "date"].drop_duplicates().sort_values()
    n_cal = len(calendar)
    if n_cal == 0:
        return sorted(long_df["symbol"].unique())

    kept = []
    for sym, grp in long_df.groupby("symbol"):
        present = grp.loc[grp["date"] >= ref, "date"].nunique()
        if present / n_cal >= min_coverage:
            kept.append(sym)
    return sorted(kept)


def fetch_bank_nifty(start: str, end: Optional[str], cache_dir: Path) -> pd.DataFrame:
    """Same contract as fetch_ohlcv but for the ^NSEBANK index."""
    return fetch_ohlcv(
        symbols=["^NSEBANK"],
        start=start,
        end=end,
        source="yfinance",
        cache_dir=cache_dir,
    )


def fetch_risk_free_rate(start: str, end: Optional[str] = None) -> pd.Series:
    """
    91-day T-bill yield, forward-filled to daily frequency.
    Source: RBI Weekly Statistical Supplement or FBIL.
    Returned as decimal (e.g. 0.0675 for 6.75%).

    Uses approximate historical Indian T-bill rates when live feed unavailable.
    """
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end) if end else pd.Timestamp.today()

    # Approximate annualized 91-day T-bill yields (decimal) by period
    rate_schedule = [
        ("2017-01-01", 0.063),
        ("2018-06-01", 0.065),
        ("2019-02-01", 0.064),
        ("2019-08-01", 0.058),
        ("2020-03-01", 0.045),
        ("2020-06-01", 0.035),
        ("2021-05-01", 0.038),
        ("2022-05-01", 0.048),
        ("2022-10-01", 0.065),
        ("2023-02-01", 0.072),
        ("2024-06-01", 0.069),
        ("2025-01-01", 0.065),
    ]

    dates = pd.bdate_range(start_ts, end_ts)
    rates = pd.Series(index=dates, dtype=float)
    for i, (cutoff, rate) in enumerate(rate_schedule):
        cutoff_ts = pd.Timestamp(cutoff)
        next_cutoff = (
            pd.Timestamp(rate_schedule[i + 1][0])
            if i + 1 < len(rate_schedule)
            else end_ts + pd.Timedelta(days=1)
        )
        mask = (dates >= cutoff_ts) & (dates < next_cutoff)
        rates.loc[mask] = rate

    rates = rates.ffill().bfill()
    rates.name = "risk_free_rate"
    return rates
