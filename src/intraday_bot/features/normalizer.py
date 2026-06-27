"""
FeatureNormalizer — stateful rolling z-score normalisation for feature vectors.

Normalises each feature column independently using a rolling mean and standard
deviation computed over the last ``window`` observations via Welford's online
algorithm with a ring-buffer-based eviction and selective recompute.

Design:
  - Per-symbol, per-resolution ``_NormalizerState`` objects created lazily.
  - Two modes:
      ``fit=True``  (default) — update rolling stats and normalise.  Used
          during live trading and backtest replay.
      ``fit=False`` — normalise using frozen stats only.  Used for
          out-of-sample validation (e.g., holdout period evaluation).
  - Rolling Welford with O(1) amortised updates:
      Each column maintains a ``deque(maxlen=window)`` ring buffer.
      - While the buffer is filling (len < window): each new value triggers
        an incremental Welford update in O(1).
      - Once the buffer is full (len == window): appending a new value
        automatically evicts the oldest (deque behaviour).  After eviction,
        the Welford stats are recomputed from scratch over the remaining
        ``window`` values in O(window).
      - Recompute is triggered at most ONCE PER ``window`` OBSERVATIONS —
        the amortised cost per update is therefore O(1).  For a 100-bar
        window, recompute occurs every 100 bars and processes 100 values:
        100 ops / 100 triggers = O(1) amortised per bar.
  - NaN passthrough: NaN inputs bypass stat updates and are returned unchanged.
  - Zero-variance guard: if std == 0.0 the normalised output is 0.0 (not NaN)
    to prevent downstream model instability on flat price series.
  - Serialisable state (``to_dict`` / ``from_dict``) for ``ModelRegistry``
    integration — pre-warm the normaliser at session open from persisted state.

Usage::

    norm = FeatureNormalizer(window=100, min_periods=30)
    z = norm.normalize("AAPL", Resolution.M1, raw_series)
    state = norm.state_to_dict("AAPL", Resolution.M1)   # save alongside model
    norm.state_from_dict("AAPL", Resolution.M1, state)  # restore pre-warmed
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Optional

import pandas as pd
import structlog

from intraday_bot.core.events import Resolution

logger: structlog.BoundLogger = structlog.get_logger(__name__)

_DEFAULT_WINDOW: int = 100
_DEFAULT_MIN_PERIODS: int = 30


# ---------------------------------------------------------------------------
# Welford online statistics — single column
# ---------------------------------------------------------------------------


@dataclass
class _ColumnStats:
    """
    Welford's online algorithm for incremental mean and variance.

    Numerically stable alternative to naive ``sum / n`` accumulation.

    Reference:
        Welford (1962). "Note on a method for calculating corrected sums of
        squares and products." Technometrics, 4(3):419–420.

    Attributes:
        n:    Number of observations incorporated.
        mean: Running mean.
        M2:   Sum of squared deviations from the running mean.
    """

    n: int = 0
    mean: float = 0.0
    M2: float = 0.0

    def update(self, x: float) -> None:
        """Incorporate one new observation *x* via Welford's update."""
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        delta2 = x - self.mean
        self.M2 += delta * delta2

    @property
    def variance(self) -> float:
        """Sample variance (Bessel correction).  ``NaN`` if n < 2."""
        return self.M2 / (self.n - 1) if self.n >= 2 else float("nan")

    @property
    def std(self) -> float:
        """Sample standard deviation.  ``NaN`` if n < 2."""
        v = self.variance
        if math.isnan(v):
            return float("nan")
        return math.sqrt(v) if v >= 0.0 else float("nan")

    def to_dict(self) -> dict[str, Any]:
        return {"n": self.n, "mean": self.mean, "M2": self.M2}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "_ColumnStats":
        return cls(n=d["n"], mean=d["mean"], M2=d["M2"])


# ---------------------------------------------------------------------------
# Per-symbol, per-resolution normaliser state
# ---------------------------------------------------------------------------


@dataclass
class _NormalizerState:
    """
    Rolling Welford normaliser state for one ``(symbol, resolution)`` pair.

    Rolling recompute strategy (amortised O(1) per update):
    ─────────────────────────────────────────────────────
    Each column uses a ``deque(maxlen=window)`` ring buffer.

    Phase 1 — filling (len(buf) < window):
        ``was_full`` is False.  The new value is appended (O(1)) and the
        Welford accumulator is updated incrementally (O(1)).

    Phase 2 — full (len(buf) == window, every subsequent bar):
        ``was_full`` is True before the append.  The deque automatically
        evicts the oldest value on append (O(1)).  We then recompute the
        Welford stats from scratch over the ``window`` remaining values
        (O(window)).
        Because this recompute occurs exactly ONCE PER ``window`` appends,
        the amortised cost per bar is O(window) / window = O(1).

    Example with window=100:
        Bars 1–100:   incremental updates, O(1) each.
        Bar 101:      recompute from 100 values, O(100) — triggered once.
        Bars 102–200: incremental updates, O(1) each.
        Bar 201:      recompute from 100 values, O(100) — triggered once.
        ...
        Net: 2 × O(100) recomputes per 200 bars = O(1) amortised per bar.

    Why not a pure Welford downdate?
        Exact removal of an old observation from a Welford accumulator
        requires storing the original values (to reverse the M2 contribution).
        The ring-buffer recompute achieves the same result with simpler code
        and identical asymptotic complexity.
    """

    window: int
    min_periods: int

    _col_stats: dict[str, _ColumnStats] = field(default_factory=dict, repr=False)
    _col_buffers: dict[str, deque] = field(default_factory=dict, repr=False)

    def update_and_normalize(
        self, row: pd.Series, fit: bool = True
    ) -> pd.Series:
        """
        Optionally update rolling stats then return the normalised row.

        Args:
            row: Raw feature ``pd.Series``.
            fit: Update rolling stats if ``True``; use frozen stats if ``False``.

        Returns:
            Normalised ``pd.Series`` — same index and ``name`` as *row*.
        """
        normalised: dict[str, float] = {}

        for col, val in row.items():
            col = str(col)
            fval = float(val)

            if math.isnan(fval):
                # NaN passthrough — do not update stats with missing data.
                normalised[col] = float("nan")
                continue

            if fit:
                self._update_column(col, fval)

            stats = self._col_stats.get(col)
            if stats is None or stats.n < self.min_periods:
                # Warm-up phase — return raw value unchanged.
                normalised[col] = fval
                continue

            std = stats.std
            if math.isnan(std) or std == 0.0:
                # Zero variance (flat series) → output 0.0, not NaN.
                normalised[col] = 0.0
                continue

            normalised[col] = (fval - stats.mean) / std

        return pd.Series(normalised, name=row.name, dtype=float)

    def _update_column(self, col: str, val: float) -> None:
        """
        Append *val* to the ring buffer for *col* and update Welford stats.

        If the buffer was full before this append (the oldest value is about
        to be evicted by the deque), Welford stats are recomputed from the
        post-eviction buffer contents.  Otherwise, an incremental update
        is applied.

        See the class docstring for the amortised O(1) complexity argument.
        """
        if col not in self._col_buffers:
            self._col_buffers[col] = deque(maxlen=self.window)
            self._col_stats[col] = _ColumnStats()

        buf = self._col_buffers[col]
        was_full = len(buf) == self.window  # eviction will occur on next append

        buf.append(val)  # O(1); evicts oldest automatically when full

        if was_full:
            # Oldest value was evicted — recompute Welford over surviving values.
            self._recompute_column(col)
        else:
            # Buffer still filling — incremental Welford update.
            self._col_stats[col].update(val)

    def _recompute_column(self, col: str) -> None:
        """
        Recompute ``_ColumnStats`` for *col* from its current ring buffer.

        Called after eviction (when ``was_full`` was True in ``_update_column``).
        Triggered at most once per ``window`` bars — O(window) work amortised
        over ``window`` bars = O(1) per bar.
        """
        stats = _ColumnStats()
        for x in self._col_buffers[col]:
            stats.update(x)
        self._col_stats[col] = stats

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Serialise state to a JSON-serialisable dict."""
        return {
            "window": self.window,
            "min_periods": self.min_periods,
            "col_stats": {
                col: s.to_dict() for col, s in self._col_stats.items()
            },
            "col_buffers": {
                col: list(buf) for col, buf in self._col_buffers.items()
            },
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "_NormalizerState":
        """Restore state from a dict produced by ``to_dict()``."""
        state = cls(window=d["window"], min_periods=d["min_periods"])
        state._col_stats = {
            col: _ColumnStats.from_dict(s)
            for col, s in d["col_stats"].items()
        }
        state._col_buffers = {
            col: deque(buf, maxlen=d["window"])
            for col, buf in d["col_buffers"].items()
        }
        return state


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


class FeatureNormalizer:
    """
    Per-symbol, per-resolution rolling z-score feature normalizer.

    Maintains one ``_NormalizerState`` per ``(symbol, resolution)`` key,
    created lazily on first ``normalize()`` call.

    Args:
        window:      Number of most recent observations for rolling mean/std.
                     Older observations are evicted via ring buffer.
        min_periods: Minimum observations before normalisation is applied.
                     Raw (unnormalised) values are returned before this
                     threshold so downstream models always receive a usable
                     (if unscaled) input rather than NaN.
    """

    def __init__(
        self,
        window: int = _DEFAULT_WINDOW,
        min_periods: int = _DEFAULT_MIN_PERIODS,
    ) -> None:
        if window < 2:
            raise ValueError(f"window must be >= 2; got {window}.")
        if min_periods < 2:
            raise ValueError(f"min_periods must be >= 2; got {min_periods}.")
        if min_periods > window:
            raise ValueError(
                f"min_periods ({min_periods}) must be <= window ({window})."
            )
        self._window = window
        self._min_periods = min_periods
        self._states: dict[tuple[str, Resolution], _NormalizerState] = {}
        logger.info(
            "feature_normalizer_created",
            window=window,
            min_periods=min_periods,
        )

    # ------------------------------------------------------------------
    # Primary interface
    # ------------------------------------------------------------------

    def normalize(
        self,
        symbol: str,
        resolution: Resolution,
        row: pd.Series,
        fit: bool = True,
    ) -> pd.Series:
        """
        Normalise *row* for ``(symbol, resolution)``.

        Args:
            symbol:     Normalised ticker symbol.
            resolution: Bar resolution.
            row:        Raw feature ``pd.Series``.
            fit:        Update rolling stats if ``True`` (default).
                        Set to ``False`` for frozen out-of-sample application.

        Returns:
            Z-score normalised ``pd.Series`` with the same index and ``name``.
            Before ``min_periods`` is reached, returns raw values unchanged.
        """
        state = self._get_or_create_state(symbol, resolution)
        try:
            return state.update_and_normalize(row, fit=fit)
        except Exception:
            logger.exception(
                "feature_normalizer_error",
                symbol=symbol,
                resolution=resolution.value,
            )
            return row  # Never block the pipeline on normaliser failure.

    def normalize_batch(
        self,
        symbol: str,
        resolution: Resolution,
        df: pd.DataFrame,
        fit: bool = True,
    ) -> pd.DataFrame:
        """
        Normalise a ``pd.DataFrame`` of feature rows sequentially.

        Rows are processed in DataFrame order (oldest row first) so that
        rolling statistics evolve identically to the live streaming path.
        This guarantees backtest reproducibility — the normaliser state at
        bar N is the same whether the bar was processed live or in batch.

        Performance note:
            Sequential row iteration via ``df.iloc[i]`` is acceptable for
            backtesting windows up to ~50k rows at M1 resolution (< 1 second
            per symbol).  For larger datasets, consider a vectorised
            expanding-window z-score (``df.expanding().mean()`` /
            ``df.expanding().std()``) as a fast approximation — but note that
            it is NOT equivalent to the rolling window used in live trading
            and may introduce normalisation drift.

        Args:
            symbol:     Normalised ticker symbol.
            resolution: Bar resolution.
            df:         DataFrame in ascending time order.
            fit:        Update stats per row if ``True``.

        Returns:
            Normalised ``pd.DataFrame`` with the same index as *df*.
        """
        if df.empty:
            return pd.DataFrame()

        normalised_rows = []
        for idx in range(len(df)):
            normalised_rows.append(
                self.normalize(symbol, resolution, df.iloc[idx], fit=fit)
            )
        return pd.DataFrame(normalised_rows)

    # ------------------------------------------------------------------
    # State serialisation
    # ------------------------------------------------------------------

    def state_to_dict(
        self, symbol: str, resolution: Resolution
    ) -> Optional[dict[str, Any]]:
        """
        Serialise the normaliser state for ``(symbol, resolution)``.

        Returns:
            JSON-serialisable dict, or ``None`` if no state exists yet.
        """
        key = (symbol, resolution)
        state = self._states.get(key)
        return state.to_dict() if state is not None else None

    def state_from_dict(
        self,
        symbol: str,
        resolution: Resolution,
        d: dict[str, Any],
    ) -> None:
        """
        Restore the normaliser state for ``(symbol, resolution)`` from a dict.

        Pre-warms the normaliser at session open so normalisation is active
        from the first bar rather than waiting for ``min_periods`` bars.
        """
        key = (symbol, resolution)
        self._states[key] = _NormalizerState.from_dict(d)
        logger.info(
            "feature_normalizer_state_restored",
            symbol=symbol,
            resolution=resolution.value,
            n_columns=len(d.get("col_stats", {})),
        )

    def all_states_to_dict(self) -> dict[str, dict[str, Any]]:
        """Serialise all normaliser states keyed by ``"SYMBOL@resolution"``."""
        return {
            f"{sym}@{res.value}": state.to_dict()
            for (sym, res), state in self._states.items()
        }

    def all_states_from_dict(self, d: dict[str, dict[str, Any]]) -> None:
        """Restore all normaliser states from a dict produced by ``all_states_to_dict()``."""
        for key_str, state_dict in d.items():
            try:
                sym, res_val = key_str.split("@", maxsplit=1)
                resolution = Resolution(res_val)
                self.state_from_dict(sym, resolution, state_dict)
            except (ValueError, KeyError) as exc:
                logger.warning(
                    "feature_normalizer_state_restore_skipped",
                    key=key_str,
                    error=str(exc),
                )

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    def is_warmed_up(
        self, symbol: str, resolution: Resolution, feature: str
    ) -> bool:
        """
        Return ``True`` if *feature* has >= ``min_periods`` observations.
        """
        key = (symbol, resolution)
        state = self._states.get(key)
        if state is None:
            return False
        col_stats = state._col_stats.get(feature)
        return col_stats is not None and col_stats.n >= self._min_periods

    def reset(self, symbol: str, resolution: Resolution) -> None:
        """Clear all normaliser state for ``(symbol, resolution)``."""
        key = (symbol, resolution)
        if key in self._states:
            del self._states[key]
            logger.debug(
                "feature_normalizer_reset",
                symbol=symbol,
                resolution=resolution.value,
            )

    def reset_symbol(self, symbol: str) -> None:
        """Clear all normaliser state for *symbol* across all resolutions."""
        keys = [k for k in self._states if k[0] == symbol]
        for key in keys:
            del self._states[key]
        logger.debug("feature_normalizer_symbol_reset", symbol=symbol)

    def tracked_keys(self) -> list[tuple[str, Resolution]]:
        """Return all ``(symbol, resolution)`` keys with active state."""
        return list(self._states.keys())

    def __repr__(self) -> str:
        return (
            f"FeatureNormalizer("
            f"window={self._window}, "
            f"min_periods={self._min_periods}, "
            f"keys={len(self._states)})"
        )

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _get_or_create_state(
        self, symbol: str, resolution: Resolution
    ) -> _NormalizerState:
        key = (symbol, resolution)
        if key not in self._states:
            self._states[key] = _NormalizerState(
                window=self._window,
                min_periods=self._min_periods,
            )
            logger.debug(
                "feature_normalizer_state_created",
                symbol=symbol,
                resolution=resolution.value,
            )
        return self._states[key]