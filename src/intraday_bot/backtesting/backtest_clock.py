"""
BacktestClock — deterministic simulated clock for historical replay.

Purpose
───────
``BacktestClock`` replaces ``time.time`` during backtest runs so that
every timestamp-dependent component (``FillRecord``, ``ManagedOrder``,
``SentimentAggregator`` decay, ``SessionGuard`` close window) operates
on the replayed bar time rather than wall-clock time.

Usage
─────
The runner calls ``clock.set(bar.timestamp)`` before processing each bar,
then ``clock.install()`` at the start of the run to patch the global
``time.time``. ``clock.uninstall()`` restores the original function.

  clock = BacktestClock()
  with clock:                   # context manager calls install/uninstall
      for bar in bars:
          clock.set(bar.timestamp)
          pipeline.on_bar(bar)

``BacktestClock`` is also injectable into components that accept a
``clock_fn: Callable[[], float]`` argument.  Pass ``clock.now`` directly.

Thread safety
─────────────
Single-threaded backtest loop only.  Not safe for concurrent access.
"""

from __future__ import annotations

import time as _time
import types
from typing import Callable, Optional

import structlog

logger: structlog.BoundLogger = structlog.get_logger(__name__)

# The real time.time reference, saved before any patching.
_REAL_TIME_TIME: Callable[[], float] = _time.time


class BacktestClock:
    """
    Simulated clock for deterministic historical replay.

    Args:
        initial_time: Starting clock value (UTC Unix timestamp).
                      Defaults to 0.0 (must be set before first use).
    """

    def __init__(self, initial_time: float = 0.0) -> None:
        self._current: float = initial_time
        self._installed: bool = False
        self._original_time_fn: Optional[Callable[[], float]] = None

    # ------------------------------------------------------------------
    # Clock control
    # ------------------------------------------------------------------

    def set(self, timestamp: float) -> None:
        """
        Advance the clock to *timestamp*.

        Args:
            timestamp: UTC Unix timestamp (float seconds).

        Raises:
            ValueError: If *timestamp* is earlier than the current clock
                        value, which would indicate a data ordering bug.
        """
        if timestamp < self._current:
            raise ValueError(
                f"BacktestClock: non-monotonic timestamp "
                f"{timestamp} < current {self._current}"
            )
        self._current = timestamp

    def set_unchecked(self, timestamp: float) -> None:
        """
        Set the clock to *timestamp* without monotonicity enforcement.

        Use only when resetting between sessions/runs.
        """
        self._current = timestamp

    def advance(self, seconds: float) -> None:
        """Advance the clock forward by *seconds*."""
        self._current += seconds

    def now(self) -> float:
        """Return the current simulated time as UTC Unix timestamp."""
        return self._current

    # ------------------------------------------------------------------
    # time.time patch
    # ------------------------------------------------------------------

    def install(self) -> None:
        """
        Patch ``time.time`` globally to return the simulated clock value.

        This makes all stdlib and third-party ``time.time()`` calls in the
        process return the replayed bar time for the duration of the backtest.

        Raises:
            RuntimeError: If the clock is already installed.
        """
        if self._installed:
            raise RuntimeError("BacktestClock.install() called while already installed")

        self._original_time_fn = _time.time
        _time.time = self.now  # type: ignore[assignment]
        self._installed = True
        logger.debug("backtest_clock_installed", current_time=self._current)

    def uninstall(self) -> None:
        """
        Restore the original ``time.time`` function.

        Safe to call even if not installed (no-op).
        """
        if self._installed and self._original_time_fn is not None:
            _time.time = self._original_time_fn  # type: ignore[assignment]
            self._original_time_fn = None
            self._installed = False
            logger.debug("backtest_clock_uninstalled")

    @property
    def is_installed(self) -> bool:
        """``True`` if the clock is currently patching ``time.time``."""
        return self._installed

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    def __enter__(self) -> "BacktestClock":
        self.install()
        return self

    def __exit__(
        self,
        exc_type: Optional[type],
        exc_val: Optional[BaseException],
        exc_tb: Optional[types.TracebackType],
    ) -> bool:
        self.uninstall()
        return False  # do not suppress exceptions

    # ------------------------------------------------------------------
    # Repr
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"BacktestClock(current={self._current:.3f}, "
            f"installed={self._installed})"
        )