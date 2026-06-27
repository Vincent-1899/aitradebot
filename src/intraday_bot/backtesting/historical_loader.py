"""
HistoricalDataLoader — load canonical historical market data for backtesting.

Supported formats
─────────────────
- Parquet (preferred): one file per symbol, columnar, fast.
- CSV: fallback for data vendor exports.

Output
──────
All data is normalised to the ``Bar`` dataclass from ``src.core.events``.
Timestamps are converted to UTC Unix float seconds.
OHLCV values are validated (high >= low, open/close within range, volume >= 0).

Usage
─────
  loader = HistoricalDataLoader(data_dir="/data/bars/1m")
  bars = loader.load(
      symbol="AAPL",
      start="2024-01-02",
      end="2024-01-31",
      resolution=60,
  )
  # Returns: list[Bar] sorted ascending by timestamp.

Data directory convention
─────────────────────────
  <data_dir>/<symbol>/<resolution>s/<YYYY-MM-DD>.parquet
  <data_dir>/<symbol>/<resolution>s/<YYYY-MM-DD>.csv

If a date-partitioned structure is not found, the loader falls back to a
flat file: ``<data_dir>/<symbol>_<resolution>s.parquet``.

Column name normalisation
─────────────────────────
Accepted column names (case-insensitive):
  timestamp / time / datetime / date / ts → timestamp
  open / o                                → open
  high / h                                → high
  low  / l                                → low
  close / c                               → close
  volume / vol / v                        → volume
  vwap                                    → vwap (optional)
"""

from __future__ import annotations

import os
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd
import structlog

from intraday_bot.core.events import Bar

logger: structlog.BoundLogger = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Column name aliases
# ---------------------------------------------------------------------------

_COLUMN_ALIASES: dict[str, str] = {
    "time": "timestamp", "datetime": "timestamp",
    "date": "timestamp", "ts": "timestamp",
    "o": "open", "h": "high", "l": "low", "c": "close",
    "vol": "volume", "v": "volume",
}

_REQUIRED_COLS: frozenset[str] = frozenset(
    {"timestamp", "open", "high", "low", "close", "volume"}
)


# ---------------------------------------------------------------------------
# HistoricalDataLoader
# ---------------------------------------------------------------------------


class HistoricalDataLoader:
    """
    Load and normalise historical OHLCV bar data for backtesting.

    Args:
        data_dir:     Root directory for historical data files.
        tz:           Timezone string for naive datetime parsing.
                      Default ``"America/New_York"`` (US equities).
        validate:     If ``True``, validate OHLCV integrity (high >= low,
                      open/close within range, volume >= 0).
        drop_invalid: If ``True``, silently drop invalid bars instead of
                      raising.  Default ``False`` (raise on first error).
    """

    def __init__(
        self,
        data_dir: str | Path,
        tz: str = "America/New_York",
        validate: bool = True,
        drop_invalid: bool = False,
    ) -> None:
        self._data_dir = Path(data_dir)
        self._tz = tz
        self._validate = validate
        self._drop_invalid = drop_invalid

        if not self._data_dir.exists():
            raise FileNotFoundError(
                f"HistoricalDataLoader: data_dir not found: {self._data_dir}"
            )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load(
        self,
        symbol: str,
        start: str | date,
        end: str | date,
        resolution: int = 60,
    ) -> list[Bar]:
        """
        Load bars for *symbol* between *start* and *end* (inclusive).

        Args:
            symbol:     Normalised ticker symbol.
            start:      Start date as ``"YYYY-MM-DD"`` string or ``date``.
            end:        End date as ``"YYYY-MM-DD"`` string or ``date``.
            resolution: Bar resolution in seconds.  Default 60 (1-minute).

        Returns:
            ``list[Bar]`` sorted ascending by timestamp.  May be empty if
            no data found.

        Raises:
            FileNotFoundError: If no data file is found for the symbol.
            ValueError: If data validation fails and ``drop_invalid=False``.
        """
        start_date = self._parse_date(start)
        end_date = self._parse_date(end)

        df = self._load_dataframe(symbol, start_date, end_date, resolution)
        if df.empty:
            logger.warning(
                "historical_loader_no_data",
                symbol=symbol,
                start=str(start_date),
                end=str(end_date),
                resolution=resolution,
            )
            return []

        df = self._normalise_columns(df)
        df = self._parse_timestamps(df)
        df = self._filter_date_range(df, start_date, end_date)

        if self._validate:
            df = self._validate_bars(df, symbol)

        bars = self._to_bar_list(df, symbol, resolution)
        logger.info(
            "historical_loader_loaded",
            symbol=symbol,
            start=str(start_date),
            end=str(end_date),
            resolution=resolution,
            bar_count=len(bars),
        )
        return bars

    def available_symbols(self, resolution: int = 60) -> list[str]:
        """
        Return a list of symbols available at *resolution* in the data directory.
        """
        symbols: list[str] = []
        res_str = f"{resolution}s"
        for entry in self._data_dir.iterdir():
            if entry.is_dir():
                res_dir = entry / res_str
                if res_dir.exists():
                    symbols.append(entry.name)
        return sorted(symbols)

    # ------------------------------------------------------------------
    # Internal: file discovery
    # ------------------------------------------------------------------

    def _load_dataframe(
        self,
        symbol: str,
        start: date,
        end: date,
        resolution: int,
    ) -> pd.DataFrame:
        """
        Locate and load the data file(s) for the symbol.

        Tries date-partitioned structure first, then flat file fallback.
        """
        res_str = f"{resolution}s"
        date_dir = self._data_dir / symbol / res_str

        if date_dir.exists():
            return self._load_date_partitioned(date_dir, start, end)

        # Flat file fallback
        for ext in (".parquet", ".csv"):
            flat = self._data_dir / f"{symbol}_{res_str}{ext}"
            if flat.exists():
                logger.debug(
                    "historical_loader_flat_file",
                    path=str(flat),
                )
                return self._read_file(flat)

        raise FileNotFoundError(
            f"HistoricalDataLoader: no data found for {symbol} "
            f"at {resolution}s resolution in {self._data_dir}"
        )

    def _load_date_partitioned(
        self,
        date_dir: Path,
        start: date,
        end: date,
    ) -> pd.DataFrame:
        """Load and concatenate all date-partitioned files in range."""
        frames: list[pd.DataFrame] = []
        for entry in sorted(date_dir.iterdir()):
            if entry.suffix not in (".parquet", ".csv"):
                continue
            try:
                file_date = date.fromisoformat(entry.stem)
            except ValueError:
                continue
            if start <= file_date <= end:
                frames.append(self._read_file(entry))

        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True)

    def _read_file(self, path: Path) -> pd.DataFrame:
        """Read a single Parquet or CSV file."""
        if path.suffix == ".parquet":
            return pd.read_parquet(path)
        return pd.read_csv(path)

    # ------------------------------------------------------------------
    # Internal: normalisation
    # ------------------------------------------------------------------

    def _normalise_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Lowercase and alias column names to canonical names."""
        df = df.copy()
        df.columns = [str(c).lower().strip() for c in df.columns]
        df = df.rename(columns=_COLUMN_ALIASES)
        missing = _REQUIRED_COLS - set(df.columns)
        if missing:
            raise ValueError(
                f"HistoricalDataLoader: missing required columns: {missing}"
            )
        return df

    def _parse_timestamps(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convert the timestamp column to UTC Unix float seconds."""
        df = df.copy()
        ts_col = df["timestamp"]

        if pd.api.types.is_numeric_dtype(ts_col):
            # Already Unix timestamps — detect if millis (> 1e12)
            if ts_col.iloc[0] > 1e12:
                df["timestamp"] = ts_col / 1000.0
            else:
                df["timestamp"] = ts_col.astype(float)
        else:
            # Parse strings/datetime objects
            parsed = pd.to_datetime(ts_col, utc=False)
            if parsed.dt.tz is None:
                parsed = parsed.dt.tz_localize(self._tz)
            df["timestamp"] = (
                parsed.dt.tz_convert("UTC").astype("int64") / 1e9
            )

        return df.sort_values("timestamp").reset_index(drop=True)

    def _filter_date_range(
        self,
        df: pd.DataFrame,
        start: date,
        end: date,
    ) -> pd.DataFrame:
        """Filter rows to the inclusive [start, end] date range."""
        start_ts = datetime(
            start.year, start.month, start.day,
            tzinfo=timezone.utc,
        ).timestamp()
        end_ts = datetime(
            end.year, end.month, end.day, 23, 59, 59,
            tzinfo=timezone.utc,
        ).timestamp()
        mask = (df["timestamp"] >= start_ts) & (df["timestamp"] <= end_ts)
        return df[mask].reset_index(drop=True)

    def _validate_bars(
        self,
        df: pd.DataFrame,
        symbol: str,
    ) -> pd.DataFrame:
        """Validate OHLCV integrity.  Drop or raise on invalid rows."""
        invalid_mask = (
            (df["high"] < df["low"])
            | (df["open"] < df["low"])
            | (df["open"] > df["high"])
            | (df["close"] < df["low"])
            | (df["close"] > df["high"])
            | (df["volume"] < 0)
            | (df["open"] <= 0)
            | (df["close"] <= 0)
        )
        n_invalid = invalid_mask.sum()
        if n_invalid > 0:
            msg = (
                f"HistoricalDataLoader: {n_invalid} invalid bars "
                f"for {symbol}"
            )
            if self._drop_invalid:
                logger.warning(msg + " — dropped")
                return df[~invalid_mask].reset_index(drop=True)
            raise ValueError(msg)
        return df

    def _to_bar_list(
        self,
        df: pd.DataFrame,
        symbol: str,
        resolution: int,
    ) -> list[Bar]:
        """Convert a validated DataFrame to a list of ``Bar`` objects."""
        vwap_col = "vwap" if "vwap" in df.columns else None
        bars: list[Bar] = []
        for row in df.itertuples(index=False):
            vwap = getattr(row, "vwap", None) if vwap_col else None
            bars.append(
                Bar(
                    symbol=symbol,
                    timestamp=float(row.timestamp),
                    open=float(row.open),
                    high=float(row.high),
                    low=float(row.low),
                    close=float(row.close),
                    volume=float(row.volume),
                    vwap=float(vwap) if vwap is not None else None,
                    resolution=resolution,
                )
            )
        return bars

    @staticmethod
    def _parse_date(d: str | date) -> date:
        if isinstance(d, date):
            return d
        return date.fromisoformat(d)