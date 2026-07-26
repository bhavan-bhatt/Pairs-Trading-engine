"""NSE equity futures: bhavcopy loading, roll logic, and continuous price series."""

from __future__ import annotations

import io
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

FO_BHAVCOPY_SUBDIR = "fo_bhavcopy"
FUTSTK = "FUTSTK"

# SBIN was listed as SBINH in some NSE bhavcopy periods.
_SYMBOL_ALIASES = {"SBINH": "SBIN"}

# Six banking tickers used for the F&O stat-arb universe.
FO_UNIVERSE = ["HDFCBANK", "ICICIBANK", "KOTAKBANK", "AXISBANK", "SBIN", "BANKBARODA"]

# NSE lot-size schedule (verify against current SEBI circulars).
_LOT_SCHEDULE: dict[str, list[tuple[pd.Timestamp, int]]] = {
    "HDFCBANK": [
        (pd.Timestamp("2017-01-01"), 550),
        (pd.Timestamp("2023-07-20"), 50),
    ],
    "ICICIBANK": [(pd.Timestamp("2017-01-01"), 1375)],
    "KOTAKBANK": [(pd.Timestamp("2017-01-01"), 400)],
    "AXISBANK": [(pd.Timestamp("2017-01-01"), 1200)],
    "SBIN": [(pd.Timestamp("2017-01-01"), 1500)],
    "BANKBARODA": [(pd.Timestamp("2017-01-01"), 5850)],
}

_OUTPUT_COLUMNS = [
    "date",
    "symbol",
    "expiry",
    "open",
    "high",
    "low",
    "close",
    "settle",
    "contracts",
    "val_inlakh",
]


@dataclass
class FuturesContract:
    symbol: str
    expiry: pd.Timestamp
    open: float
    high: float
    low: float
    close: float
    settle: float
    contracts: int
    val_inlakh: float


def normalize_fo_symbol(symbol: str) -> str:
    """Map legacy NSE symbols (e.g. SBINH) to canonical tickers."""
    sym = symbol.strip().upper()
    return _SYMBOL_ALIASES.get(sym, sym)


def compute_lot_size(symbol: str, as_of: pd.Timestamp) -> int:
    """
    Return NSE equity-futures lot size for `symbol` effective on `as_of`.

    HDFCBANK dropped from 550 to 50 post-merger (Jul 2023) — must be correct
    for 2023 position sizing.
    """
    sym = normalize_fo_symbol(symbol)
    schedule = _LOT_SCHEDULE.get(sym)
    if schedule is None:
        raise ValueError(f"No lot-size schedule for symbol {sym!r}")
    as_of = pd.Timestamp(as_of)
    lot = schedule[0][1]
    for effective_date, size in schedule:
        if as_of >= effective_date:
            lot = size
    return lot


def _normalize_bhavcopy_frame(df: pd.DataFrame, trade_date: pd.Timestamp) -> pd.DataFrame:
    """Standardize raw bhavcopy columns to the internal long schema."""
    if df.empty:
        return pd.DataFrame(columns=_OUTPUT_COLUMNS)

    upper_cols = {c.upper().strip(): c for c in df.columns}

    # NSE UDIFF format (2024+): FinInstrmTp=STF, TckrSymb, XpryDt, ClsPric, ...
    if "FININSTRMTP" in upper_cols or "FinInstrmTp" in df.columns:
        out = df.copy()
        out = out[out["FinInstrmTp"].astype(str).str.upper() == "STF"]
        out = out.assign(
            symbol=out["TckrSymb"].astype(str).str.strip().str.upper().map(normalize_fo_symbol),
            expiry=pd.to_datetime(out["XpryDt"], errors="coerce"),
            open=pd.to_numeric(out["OpnPric"], errors="coerce"),
            high=pd.to_numeric(out["HghPric"], errors="coerce"),
            low=pd.to_numeric(out["LwPric"], errors="coerce"),
            close=pd.to_numeric(out["ClsPric"], errors="coerce"),
            settle=pd.to_numeric(out["SttlmPric"], errors="coerce"),
            contracts=pd.to_numeric(out["TtlTradgVol"], errors="coerce").fillna(0).astype(int),
            val_inlakh=pd.to_numeric(out["TtlTrfVal"], errors="coerce") / 100_000.0,
            date=pd.Timestamp(trade_date).normalize(),
        )
        out = out.dropna(subset=["symbol", "expiry", "close"])
        return out[_OUTPUT_COLUMNS]

    # Legacy format (pre-2024): INSTRUMENT=FUTSTK, SYMBOL, EXPIRY_DT, ...
    col_map = {c.upper().strip(): c for c in df.columns}
    rename = {}
    for src, dst in [
        ("SYMBOL", "symbol"),
        ("INSTRUMENT", "instrument"),
        ("EXPIRY_DT", "expiry"),
        ("OPEN", "open"),
        ("HIGH", "high"),
        ("LOW", "low"),
        ("CLOSE", "close"),
        ("SETTLE_PR", "settle"),
        ("CONTRACTS", "contracts"),
        ("VAL_INLAKH", "val_inlakh"),
    ]:
        if src in col_map:
            rename[col_map[src]] = dst

    out = df.rename(columns=rename)
    if "instrument" in out.columns:
        out = out[out["instrument"].astype(str).str.upper() == FUTSTK]

    out["symbol"] = out["symbol"].astype(str).str.strip().str.upper().map(normalize_fo_symbol)
    out["expiry"] = pd.to_datetime(out["expiry"], errors="coerce", format="mixed")
    out["date"] = pd.Timestamp(trade_date).normalize()

    for col in ["open", "high", "low", "close", "settle", "val_inlakh"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out["contracts"] = pd.to_numeric(out["contracts"], errors="coerce").fillna(0).astype(int)

    out = out.dropna(subset=["symbol", "expiry", "close"])
    return out[_OUTPUT_COLUMNS]


def parse_fo_bhavcopy_bytes(content: bytes, trade_date: pd.Timestamp) -> pd.DataFrame:
    """Parse a single-day F&O bhavcopy CSV (plain or inside a zip)."""
    if not content:
        return pd.DataFrame(columns=_OUTPUT_COLUMNS)

    if content[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(content)) as zf:
            csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
            if not csv_names:
                return pd.DataFrame(columns=_OUTPUT_COLUMNS)
            content = zf.read(csv_names[0])

    text = content.decode("utf-8", errors="replace")
    raw = pd.read_csv(io.StringIO(text))
    return _normalize_bhavcopy_frame(raw, trade_date)


def fo_bhavcopy_path(raw_dir: Path, trade_date: pd.Timestamp) -> Path:
    return raw_dir / FO_BHAVCOPY_SUBDIR / f"{pd.Timestamp(trade_date).strftime('%Y-%m-%d')}.parquet"


def save_fo_bhavcopy_day(df: pd.DataFrame, raw_dir: Path, trade_date: pd.Timestamp) -> Path:
    path = fo_bhavcopy_path(raw_dir, trade_date)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def _nse_session():
    import requests

    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
            ),
            "Accept": "*/*",
            "Accept-Language": "en-US,en;q=0.9",
            "Referer": "https://www.nseindia.com/",
        }
    )
    session.get("https://www.nseindia.com", timeout=30)
    return session


def _fo_bhavcopy_urls(trade_date: pd.Timestamp) -> list[str]:
    """Candidate NSE URLs for a trading day's F&O bhavcopy (format changed over time)."""
    dt = pd.Timestamp(trade_date)
    yyyymmdd = dt.strftime("%Y%m%d")
    mon = dt.strftime("%b").upper()
    dd = f"{dt.day:02d}"
    yy = f"{dt.year % 100:02d}"

    return [
        # UDIFF format (2024+)
        f"https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_{yyyymmdd}_F_0000.csv.zip",
        # Legacy historical path (2017–2023)
        f"https://nsearchives.nseindia.com/content/historical/DERIVATIVES/{dt.year}/{mon}/fo{dd}{mon}{dt.year}bhav.csv.zip",
        # Older archives mirror
        f"https://www.nseindia.com/content/historical/DERIVATIVES/{dt.year}/{mon}/fo{dd}{mon}{dt.year}bhav.csv.zip",
        f"https://www.nseindia.com/archives/fo/bhav/fo{dd}{dt.month:02d}{yy}.zip",
    ]


def download_fo_bhavcopy_day(
    trade_date: pd.Timestamp,
    raw_dir: Path,
    symbols: Optional[list[str]] = None,
    session=None,
    retries: int = 3,
    pause_sec: float = 0.35,
) -> Optional[pd.DataFrame]:
    """
    Download one day of F&O bhavcopy from NSE, optionally filter symbols, cache parquet.
    Returns None if the file is unavailable (holiday / pre-listing).
    """
    import requests

    trade_date = pd.Timestamp(trade_date).normalize()
    out_path = fo_bhavcopy_path(raw_dir, trade_date)
    if out_path.exists():
        df = pd.read_parquet(out_path)
        return df

    sess = session or _nse_session()
    content: Optional[bytes] = None
    for url in _fo_bhavcopy_urls(trade_date):
        for attempt in range(retries):
            try:
                resp = sess.get(url, timeout=60)
                if resp.status_code == 200 and resp.content[:2] == b"PK":
                    content = resp.content
                    break
            except requests.RequestException:
                pass
            time.sleep(pause_sec * (attempt + 1))
        if content:
            break

    if not content:
        return None

    df = parse_fo_bhavcopy_bytes(content, trade_date)
    if symbols is not None:
        sym_set = {normalize_fo_symbol(s) for s in symbols}
        df = df[df["symbol"].isin(sym_set)]

    if df.empty:
        return None

    save_fo_bhavcopy_day(df, raw_dir, trade_date)
    time.sleep(pause_sec)
    return df


def load_fo_bhavcopy(
    raw_dir: Path,
    symbol: str,
    start: str,
    end: str,
) -> pd.DataFrame:
    """
    Read cached bhavcopy parquet files in [start, end], filter to `symbol`
    FUTSTK rows, and return long-format OHLCV.

    Missing files (holidays) are skipped silently.
    """
    sym = normalize_fo_symbol(symbol)
    start_ts = pd.Timestamp(start).normalize()
    end_ts = pd.Timestamp(end).normalize()
    bhav_dir = raw_dir / FO_BHAVCOPY_SUBDIR

    if not bhav_dir.exists():
        return pd.DataFrame(columns=_OUTPUT_COLUMNS)

    frames: list[pd.DataFrame] = []
    for path in sorted(bhav_dir.glob("*.parquet")):
        try:
            day = pd.Timestamp(path.stem)
        except ValueError:
            continue
        if day < start_ts or day > end_ts:
            continue
        day_df = pd.read_parquet(path)
        day_df = day_df[day_df["symbol"] == sym]
        if not day_df.empty:
            frames.append(day_df)

    if not frames:
        return pd.DataFrame(columns=_OUTPUT_COLUMNS)

    out = pd.concat(frames, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"]).dt.normalize()
    out["expiry"] = pd.to_datetime(out["expiry"])
    return out.sort_values(["date", "expiry"]).reset_index(drop=True)


def get_front_month_series(
    fo_df: pd.DataFrame,
    roll_days_before_expiry: int = 3,
) -> pd.DataFrame:
    """
    Select the active front-month contract per day with early roll logic.

    Within `roll_days_before_expiry` calendar days of expiry, switch to the
    next-month contract.  Column `rolled` is True when the active expiry
    changes; `roll_gap` is new_close - old_close on roll days (same-day).
    """
    if fo_df.empty:
        return pd.DataFrame(
            columns=[
                "open",
                "high",
                "low",
                "close",
                "settle",
                "contracts",
                "val_inlakh",
                "expiry",
                "rolled",
                "roll_gap",
            ]
        )

    df = fo_df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df["expiry"] = pd.to_datetime(df["expiry"])
    df = df.sort_values(["date", "expiry"])

    rows: list[dict] = []
    prev_expiry: Optional[pd.Timestamp] = None

    for trade_date, day_df in df.groupby("date", sort=True):
        day_df = day_df.sort_values("expiry").reset_index(drop=True)
        if day_df.empty:
            continue

        front = day_df.iloc[0]
        days_to_expiry = (front["expiry"] - trade_date).days
        rolled = False
        roll_gap = 0.0

        if days_to_expiry <= roll_days_before_expiry and len(day_df) > 1:
            nxt = day_df.iloc[1]
            roll_gap = float(nxt["close"] - front["close"])
            active = nxt
            rolled = prev_expiry is None or active["expiry"] != prev_expiry
        else:
            active = front
            rolled = prev_expiry is not None and active["expiry"] != prev_expiry
            if rolled and len(day_df) > 1:
                old_row = day_df[day_df["expiry"] == prev_expiry]
                if not old_row.empty:
                    roll_gap = float(active["close"] - old_row.iloc[0]["close"])

        prev_expiry = active["expiry"]
        rows.append(
            {
                "date": trade_date,
                "open": active["open"],
                "high": active["high"],
                "low": active["low"],
                "close": active["close"],
                "settle": active["settle"],
                "contracts": active["contracts"],
                "val_inlakh": active["val_inlakh"],
                "expiry": active["expiry"],
                "rolled": rolled,
                "roll_gap": roll_gap,
            }
        )

    out = pd.DataFrame(rows).set_index("date").sort_index()
    return out


def build_continuous_futures(
    front_month: pd.DataFrame,
    method: str = "panama",
) -> pd.DataFrame:
    """
    Remove roll jumps from the front-month series.

    method='panama' (default): add each roll gap to all prior prices — preserves
    simple returns exactly.  Use for Kalman / OU calibration.

    method='ratio': multiply prior prices by (new/old) at each roll — for display
    or Sharpe on notional; do NOT use for signal generation.
    """
    if front_month.empty:
        return pd.DataFrame(
            columns=["date", "adj_close", "raw_close", "rolled", "expiry", "roll_gap"]
        )

    df = front_month.sort_index().copy()
    raw_close = df["close"].astype(float).copy()
    roll_gap = df.get("roll_gap", pd.Series(0.0, index=df.index)).astype(float)
    rolled = df.get("rolled", pd.Series(False, index=df.index)).astype(bool)

    if method == "panama":
        adj_close = raw_close.copy()
        for i in range(len(df)):
            if rolled.iloc[i] and roll_gap.iloc[i] != 0:
                adj_close.iloc[:i] = adj_close.iloc[:i] + roll_gap.iloc[i]
    elif method == "ratio":
        cumulative_ratio = 1.0
        adj = np.empty(len(df))
        for i in reversed(range(len(df))):
            adj[i] = raw_close.iloc[i] * cumulative_ratio
            if rolled.iloc[i] and i > 0:
                old_close = raw_close.iloc[i] - roll_gap.iloc[i]
                new_close = raw_close.iloc[i]
                if old_close != 0:
                    cumulative_ratio *= new_close / old_close
        adj_close = pd.Series(adj, index=df.index)
    else:
        raise ValueError(f"Unknown adjustment method: {method!r}")

    return pd.DataFrame(
        {
            "date": df.index,
            "adj_close": adj_close.values,
            "raw_close": raw_close.values,
            "rolled": rolled.values,
            "expiry": df["expiry"].values,
            "roll_gap": roll_gap.values,
        }
    ).set_index("date")


def compute_roll_cost(
    roll_dates: pd.DatetimeIndex,
    front_month: pd.DataFrame,
    lot_size: int,
    position_sign: float = 1.0,
) -> pd.Series:
    """
    P&L impact of rolling on each roll date.

    roll_cost = (next_close - front_close) × lot_size × position_sign
    Negative = cost (contango premium on roll).
    """
    costs: dict[pd.Timestamp, float] = {}
    for dt in roll_dates:
        ts = pd.Timestamp(dt).normalize()
        if ts not in front_month.index:
            continue
        gap = float(front_month.loc[ts, "roll_gap"])
        costs[ts] = -gap * lot_size * position_sign
    return pd.Series(costs, dtype=float).sort_index()
