"""
TradingClock abstraction for the intraday trading bot.

All time-dependent modules must accept a ``TradingClock`` instance rather
than calling ``datetime.now()`` directly. This decoupling allows the
``BacktestRunner`` to inject a ``SimulatedClock`` and replay history at
any speed without modifying strategy or risk logic.

Classes:
    TradingClock    -- Abstract base class.
    LiveClock       -- Returns the real system UTC time.
    SimulatedClock  -- Deterministic clock driven by explicit ``tick()`` calls.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Optional

import structlog

logger: structlog.BoundLogger = structlog.get_logger(__name__)


class TradingClock(ABC):
    """
    Abstract clock interface.

    All modules that need the current time must call ``now()`` on an
    injected ``TradingClock`` instance.
    """

    @abstractmethod
    def now(self) -> datetime:
        """Return the current UTC-aware datetime."""

    @staticmethod
    def is_utc_aware(dt: datetime) -> bool:
        """Return ``True`` if *dt* carries UTC timezone info."""
        return dt.tzinfo is not None and dt.tzinfo.utcoffset(dt) is not None


class LiveClock(TradingClock):
    """
    Production clock that returns the real system time in UTC.

    Example::

        clock = LiveClock()
        now = clock.now()
        assert now.tzinfo == timezone.utc
    """

    def now(self) -> datetime:
        """Return ``datetime.now(tz=timezone.utc)``."""
        return datetime.now(tz=timezone.utc)

    def __repr__(self) -> str:
        return "LiveClock()"


class SimulatedClock(TradingClock):
    """
    Deterministic clock for backtesting and unit testing.

    Time does not advance automatically. The ``BacktestRunner`` calls
    ``tick(new_time)`` to advance the clock as it replays historical bars.

    Args:
        initial_time: Starting UTC datetime. If omitted, defaults to
            Unix epoch (1970-01-01T00:00:00Z).

    Raises:
        ValueError: If *initial_time* is not UTC-aware.

    Example::

        from datetime import datetime, timezone, timedelta

        clock = SimulatedClock(datetime(2024, 1, 15, 9, 30, tzinfo=timezone.utc))
        clock.tick(clock.now() + timedelta(minutes=1))
        assert clock.now().minute == 31
    """

    _EPOCH: datetime = datetime(1970, 1, 1, tzinfo=timezone.utc)

    def __init__(self, initial_time: Optional[datetime] = None) -> None:
        start = initial_time if initial_time is not None else self._EPOCH
        if start.tzinfo is None:
            raise ValueError(
                f"SimulatedClock initial_time must be UTC-aware; got {start!r}."
            )
        self._current: datetime = start
        logger.debug("simulated_clock_initialized", initial_time=str(start))

    def now(self) -> datetime:
        """Return the current simulated UTC time."""
        return self._current

    def tick(self, new_time: datetime) -> None:
        """
        Advance the clock to *new_time*.

        Args:
            new_time: The next simulated time. Must be UTC-aware and must not
                be earlier than the current time.

        Raises:
            ValueError: If *new_time* is naive or moves the clock backward.
        """
        if new_time.tzinfo is None:
            raise ValueError(
                f"SimulatedClock.tick() requires a UTC-aware datetime; got {new_time!r}."
            )
        if new_time < self._current:
            raise ValueError(
                f"SimulatedClock cannot go backward: "
                f"current={self._current.isoformat()!r}, "
                f"requested={new_time.isoformat()!r}."
            )
        previous = self._current
        self._current = new_time
        logger.debug(
            "simulated_clock_ticked",
            previous=str(previous),
            current=str(self._current),
        )

    def reset(self, new_time: Optional[datetime] = None) -> None:
        """
        Reset the clock to *new_time* or to the Unix epoch.

        Bypasses the monotonicity guard — intended for test teardown and
        backtest re-runs only.

        Args:
            new_time: Target reset time (UTC-aware). Defaults to Unix epoch.

        Raises:
            ValueError: If *new_time* is not UTC-aware.
        """
        target = new_time if new_time is not None else self._EPOCH
        if target.tzinfo is None:
            raise ValueError(
                f"SimulatedClock.reset() requires a UTC-aware datetime; got {target!r}."
            )
        self._current = target
        logger.debug("simulated_clock_reset", current=str(self._current))

    def __repr__(self) -> str:
        return f"SimulatedClock(current={self._current.isoformat()!r})"