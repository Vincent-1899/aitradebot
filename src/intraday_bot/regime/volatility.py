"""
Volatility estimation utilities for intraday regime detection.

Provides a collection of stateless and stateful estimators that operate on
canonical ``pd.DataFrame`` bar data (columns: open, high, low, close, volume).
All estimators accept DataFrames produced by ``FeatureStore.get()`` — they
access columns by name and tolerate NaN values gracefully.

Estimators provided:

  Stateless (operate on a DataFrame window):
    - ``realized_volatility``       — annualised std of log returns
    - ``garman_klass_volatility``   — range-based; lower variance than
                                      realised vol for the same sample size
    - ``parkinson_volatility``      — high-low range estimator; efficient
                                      for intraday where open≈close
    - ``yang_zhang_volatility``     — accounts for overnight gaps; less
                                      relevant intraday but included for
                                      completeness when D1 bars are used
    - ``atr_normalised``            — mean(ATR) / mean(close) as a simple
                                      relative volatility proxy when ATR
                                      is already in the feature vector

  Stateful rolling (``RollingVolatilityEstimator``):
    - Wraps ``realized_volatility`` in an incrementally-updated state so
      the ``RegimeClassifier`` can retrieve the latest vol estimate in O(1)
      after each bar without recomputing over the full window.

All estimators return ``float`` (or ``np.nan`` on insufficient data).
All annualisation uses per-resolution factors derived from typical US equity
market hours (390 minutes/day, 252 trading days).

Assumptions:
  - Input DataFrames use lowercase column names: ``open``, ``high``, ``low``,
    ``close``, ``volume``.  The feature-store rows produced by Phase 3 use
    ``close``, ``log_return``, ``atr``, ``rolling_vol`` etc.  Each estimator
    documents which columns it requires.
  - Prices are positive floats.  NaN rows are dropped internally.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Optional

import numpy as np
import pandas as pd
import structlog

from intraday_bot.core.events import Resolution

logger: structlog.BoundLogger = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Annualisation factors per resolution
# (independent copy — avoids importing from the feature layer)
# ---------------------------------------------------------------------------

_TRADING_DAYS = 252
_MINUTES_PER_DAY = 390  # standard US equity session

_ANNUALISATION: dict[Resolution, float] = {
    Resolution.S1:   math.sqrt(_TRADING_DAYS * _MINUTES_PER_DAY * 60),
    Resolution.M1:   math.sqrt(_TRADING_DAYS * _MINUTES_PER_DAY),
    Resolution.M5:   math.sqrt(_TRADING_DAYS * _MINUTES_PER_DAY / 5),
    Resolution.M15:  math.sqrt(_TRADING_DAYS * _MINUTES_PER_DAY / 15),
    Resolution.H1:   math.sqrt(_TRADING_DAYS * 6.5),
    Resolution.D1:   math.sqrt(_TRADING_DAYS),
}

_DEFAULT_ANNUALISATION = math.sqrt(_TRADING_DAYS * _MINUTES_PER_DAY)


def _ann_factor(resolution: Optional[Resolution]) -> float:
    if resolution is None:
        return _DEFAULT_ANNUALISATION
    return _ANNUALISATION.get(resolution, _DEFAULT_ANNUALISATION)


# ---------------------------------------------------------------------------
# Stateless estimators
# ---------------------------------------------------------------------------


def realized_volatility(
    df: pd.DataFrame,
    resolution: Optional[Resolution] = None,
    log_return_col: str = "log_return",
) -> float:
    """
    Annualised realised volatility as std(log_returns) × annualisation_factor.

    Requires column: ``log_return`` (pre-computed by TechnicalFeatureEngine)
    or raw ``close`` prices if ``log_return_col`` is absent.

    Args:
        df:             Feature DataFrame, oldest row first.
        resolution:     Bar resolution for annualisation.
        log_return_col: Column name for log returns.

    Returns:
        Annualised volatility as a float, or ``np.nan`` if fewer than 2
        valid observations are present.
    """
    if df.empty:
        return float("nan")

    if log_return_col in df.columns:
        rets = df[log_return_col].dropna().astype(float)
    elif "close" in df.columns:
        close = df["close"].dropna().astype(float)
        if len(close) < 2:
            return float("nan")
        rets = np.log(close / close.shift(1)).dropna()
    else:
        return float("nan")

    if len(rets) < 2:
        return float("nan")

    ann = _ann_factor(resolution)
    return float(np.std(rets, ddof=1) * ann)


def garman_klass_volatility(
    df: pd.DataFrame,
    resolution: Optional[Resolution] = None,
) -> float:
    """
    Garman-Klass range-based volatility estimator.

    More efficient than realised vol for the same sample size because it
    uses the full intrabar range.  Requires columns: ``open``, ``high``,
    ``low``, ``close``.

    Formula (per-bar squared vol contribution):
        σ²_bar = 0.5 × (ln(H/L))² − (2ln2 − 1) × (ln(C/O))²

    Reference:
        Garman & Klass (1980). "On the Estimation of Security Price
        Volatilities from Historical Data." Journal of Business, 53(1):67–78.

    Args:
        df:         Feature DataFrame with OHLC columns.
        resolution: Bar resolution for annualisation.

    Returns:
        Annualised Garman-Klass volatility, or ``np.nan`` on insufficient data.
    """
    required = {"open", "high", "low", "close"}
    if not required.issubset(df.columns):
        return float("nan")

    sub = df[["open", "high", "low", "close"]].dropna().astype(float)
    if len(sub) < 2:
        return float("nan")

    o = sub["open"].values
    h = sub["high"].values
    lw = sub["low"].values
    c = sub["close"].values

    # Guard against non-positive prices
    mask = (o > 0) & (h > 0) & (lw > 0) & (c > 0) & (h >= lw)
    if mask.sum() < 2:
        return float("nan")

    o, h, lw, c = o[mask], h[mask], lw[mask], c[mask]

    hl2 = 0.5 * (np.log(h / lw) ** 2)
    co2 = (2.0 * math.log(2) - 1.0) * (np.log(c / o) ** 2)
    variance_per_bar = hl2 - co2

    # Mean variance per bar × annualisation
    ann = _ann_factor(resolution)
    mean_var = float(np.mean(variance_per_bar))
    if mean_var < 0.0:
        mean_var = 0.0
    return math.sqrt(mean_var) * ann


def parkinson_volatility(
    df: pd.DataFrame,
    resolution: Optional[Resolution] = None,
) -> float:
    """
    Parkinson high-low range volatility estimator.

    Efficient for intraday data where the open equals or approximates the
    prior close (i.e. no meaningful overnight gap).  Requires columns:
    ``high``, ``low``.

    Formula:
        σ = sqrt( mean( (ln(H/L))² ) / (4 × ln2) ) × annualisation_factor

    Reference:
        Parkinson (1980). "The Extreme Value Method for Estimating the
        Variance of the Rate of Return." Journal of Business, 53(1):61–65.

    Args:
        df:         Feature DataFrame with ``high`` and ``low`` columns.
        resolution: Bar resolution for annualisation.

    Returns:
        Annualised Parkinson volatility, or ``np.nan`` on insufficient data.
    """
    if not {"high", "low"}.issubset(df.columns):
        return float("nan")

    sub = df[["high", "low"]].dropna().astype(float)
    mask = (sub["high"] > 0) & (sub["low"] > 0) & (sub["high"] >= sub["low"])
    sub = sub[mask]
    if len(sub) < 2:
        return float("nan")

    hl_log_sq = (np.log(sub["high"].values / sub["low"].values) ** 2)
    mean_sq = float(np.mean(hl_log_sq))
    variance = mean_sq / (4.0 * math.log(2))
    ann = _ann_factor(resolution)
    return math.sqrt(variance) * ann


def yang_zhang_volatility(
    df: pd.DataFrame,
    resolution: Optional[Resolution] = None,
    k: float = 0.34,
) -> float:
    """
    Yang-Zhang volatility estimator.

    Combines overnight (close-to-open) and open-to-close variance with the
    Rogers-Satchell range variance.  Handles overnight jumps correctly.
    Most useful at D1 resolution; included here for completeness.

    Requires columns: ``open``, ``high``, ``low``, ``close``.  Needs at
    least 3 rows (to compute prev_close for the first bar).

    Args:
        df:         Feature DataFrame with OHLC columns.
        resolution: Bar resolution for annualisation.
        k:          Weighting constant (default 0.34 per Yang-Zhang).

    Returns:
        Annualised Yang-Zhang volatility, or ``np.nan`` on insufficient data.
    """
    required = {"open", "high", "low", "close"}
    if not required.issubset(df.columns):
        return float("nan")

    sub = df[["open", "high", "low", "close"]].dropna().astype(float)
    if len(sub) < 3:
        return float("nan")

    o = sub["open"].values
    h = sub["high"].values
    lw = sub["low"].values
    c = sub["close"].values
    c_prev = np.roll(c, 1)
    c_prev[0] = np.nan

    # Overnight return variance
    with np.errstate(divide="ignore", invalid="ignore"):
        overnight = np.log(o[1:] / c_prev[1:])
        open_close = np.log(c[1:] / o[1:])
        rs = (
            np.log(h[1:] / c[1:]) * np.log(h[1:] / o[1:])
            + np.log(lw[1:] / c[1:]) * np.log(lw[1:] / o[1:])
        )

    def _var(arr: np.ndarray) -> float:
        clean = arr[np.isfinite(arr)]
        if len(clean) < 2:
            return float("nan")
        return float(np.var(clean, ddof=1))

    sigma2_overnight = _var(overnight)
    sigma2_open_close = _var(open_close)
    sigma2_rs = float(np.nanmean(rs[np.isfinite(rs)]))

    if any(math.isnan(v) for v in [sigma2_overnight, sigma2_open_close, sigma2_rs]):
        return float("nan")

    n = len(overnight)
    alpha = k / (k + (n + 1) / (n - 1))
    var = alpha * sigma2_overnight + (1 - alpha) * sigma2_open_close + sigma2_rs
    if var < 0.0:
        return float("nan")

    ann = _ann_factor(resolution)
    return math.sqrt(var) * ann


def atr_normalised(
    df: pd.DataFrame,
) -> float:
    """
    Relative ATR proxy: mean(atr) / mean(close).

    Requires columns ``atr`` and ``close`` (pre-computed by Phase 3
    TechnicalFeatureEngine).  Returns a dimensionless volatility proxy
    that is fast to compute and available from the existing feature vector
    without raw OHLC data.

    Args:
        df: Feature DataFrame with ``atr`` and ``close`` columns.

    Returns:
        Float ∈ (0, ∞), or ``np.nan`` on insufficient data.
    """
    if not {"atr", "close"}.issubset(df.columns):
        return float("nan")
    atr = df["atr"].dropna().astype(float)
    close = df["close"].dropna().astype(float)
    n = min(len(atr), len(close))
    if n < 1:
        return float("nan")
    mean_close = float(close.iloc[-n:].mean())
    if mean_close <= 0.0:
        return float("nan")
    return float(atr.iloc[-n:].mean()) / mean_close


# ---------------------------------------------------------------------------
# Stateful rolling estimator
# ---------------------------------------------------------------------------


class RollingVolatilityEstimator:
    """
    Stateful O(1)-amortised rolling realised volatility estimator.

    Maintains a ``deque(maxlen=window)`` of log returns.  Each call to
    ``update()`` appends the new return and computes vol over the window.
    The underlying ``numpy`` std call is O(window) but is only invoked
    when a new bar arrives — one call per bar regardless of window size.

    Args:
        window:     Rolling window length in bars.
        resolution: Bar resolution used for annualisation.
        min_periods: Minimum observations before a non-NaN result is returned.
    """

    def __init__(
        self,
        window: int = 30,
        resolution: Optional[Resolution] = None,
        min_periods: int = 10,
    ) -> None:
        if window < 2:
            raise ValueError(f"window must be >= 2; got {window}.")
        self._window = window
        self._min_periods = max(min_periods, 2)
        self._ann = _ann_factor(resolution)
        self._buf: deque[float] = deque(maxlen=window)
        self._prev_close: Optional[float] = None
        self._last_vol: float = float("nan")

    def update(self, close: float) -> float:
        """
        Incorporate a new close price and return the updated volatility.

        Args:
            close: Close price of the latest bar (positive float).

        Returns:
            Annualised rolling realised volatility, or ``np.nan`` during
            warm-up (fewer than ``min_periods`` returns in the buffer).
        """
        if not math.isfinite(close) or close <= 0.0:
            return self._last_vol

        if self._prev_close is not None and self._prev_close > 0.0:
            try:
                log_ret = math.log(close / self._prev_close)
                self._buf.append(log_ret)
            except ValueError:
                pass

        self._prev_close = close

        if len(self._buf) < self._min_periods:
            return float("nan")

        self._last_vol = float(np.std(list(self._buf), ddof=1)) * self._ann
        return self._last_vol

    def current(self) -> float:
        """Return the most recently computed volatility without updating."""
        return self._last_vol

    def reset(self) -> None:
        """Clear all state."""
        self._buf.clear()
        self._prev_close = None
        self._last_vol = float("nan")

    @property
    def window(self) -> int:
        return self._window

    @property
    def count(self) -> int:
        """Number of log returns currently in the buffer."""
        return len(self._buf)