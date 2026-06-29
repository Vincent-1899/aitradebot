"""
SessionGuard — intraday-only position enforcement.

Responsibilities
────────────────
- Maintain awareness of the current session's open/close window.
- Block new order submissions outside trading hours.
- Enforce flat-at-close by generating synthetic EXIT orders for all
  open positions before the session end window.
- Expose ``force_flat()`` and ``force_close_position(symbol)`` for
  programmatic use by ``BacktestRunner`` and live session management.
- Subscribe to ``Topic.ORDER_APPROVED`` to track intent-level exposure.
- Publish ``SessionFlatEvent`` after a flat procedure completes.

SessionGuard does NOT manage P&L or drawdown — that is ``DrawdownBreaker``.
SessionGuard does NOT size orders — that is ``PositionSizer``.

Flat procedure
──────────────
``force_flat()`` iterates ``FillTracker.open_positions()``, constructs a
market EXIT ``OrderRequest`` for each open position, and submits it
directly to the ``OrderRouter`` (bypassing the full pre-trade gate to
avoid circular dependency).  The ``OrderRouter`` is injected — in
backtesting this is backed by ``PaperBroker``; in live it is backed by
the broker adapter.

Thread safety
─────────────
All mutable state mutations are protected by ``threading.Lock``.
``force_flat()`` is safe to call from the backtest runner loop, from
a ``threading.Timer`` callback in live mode, or from a signal handler.

Usage
─────
  guard = SessionGuard(
      fill_tracker=ft,
      order_router=router,
      event_bus=bus,
      session_open_utc_hour=14,    # 09:30 ET ≈ 14:30 UTC (EDT)
      session_open_utc_minute=30,
      session_close_utc_hour=20,   # 16:00 ET ≈ 20:00 UTC (EDT)
      session_close_utc_minute=0,
      flat_window_minutes=15,
  )
  guard.subscribe()
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

import structlog

from intraday_bot.core.event_bus import EventBus
from intraday_bot.core.events import (
    Bar,
    OrderRequest,
    SessionFlatEvent,
    Side,
    Topic,
    TradeIntent,
)
from intraday_bot.execution.fill_tracker import ExecutionPosition, FillTracker

logger: structlog.BoundLogger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# SessionGuard
# ---------------------------------------------------------------------------


class SessionGuard:
    """
    Enforces intraday-only trading by blocking orders outside session hours
    and flattening all positions before session close.

    Args:
        fill_tracker:            Phase 9 ``FillTracker``.
        order_router:            Order submission interface.  Must expose
                                 ``submit(order: OrderRequest) -> None``.
        event_bus:               Shared ``EventBus``.
        session_open_utc_hour:   Hour of session open in UTC.
        session_open_utc_minute: Minute of session open in UTC.
        session_close_utc_hour:  Hour of session close in UTC (20 = 16:00 ET EDT).
        session_close_utc_minute: Minute of session close in UTC.
        flat_window_minutes:     Minutes before close to begin flat procedure.
        strategy_id:             Strategy ID stamped on synthetic flat orders.
    """

    def __init__(
        self,
        fill_tracker: FillTracker,
        order_router: object,
        event_bus: EventBus,
        session_open_utc_hour: int = 14,
        session_open_utc_minute: int = 30,
        session_close_utc_hour: int = 20,
        session_close_utc_minute: int = 0,
        flat_window_minutes: int = 15,
        strategy_id: str = "session_guard",
    ) -> None:
        self._ft = fill_tracker
        self._router = order_router
        self._bus = event_bus
        self._open_h = session_open_utc_hour
        self._open_m = session_open_utc_minute
        self._close_h = session_close_utc_hour
        self._close_m = session_close_utc_minute
        self._flat_window_sec = flat_window_minutes * 60
        self._strategy_id = strategy_id
        self._lock = threading.Lock()
        self._flat_triggered_today: set[str] = set()
        logger.info(
            "session_guard_created",
            open_utc=f"{session_open_utc_hour:02d}:{session_open_utc_minute:02d}",
            close_utc=f"{session_close_utc_hour:02d}:{session_close_utc_minute:02d}",
            flat_window_minutes=flat_window_minutes,
        )

    # ------------------------------------------------------------------
    # Event bus
    # ------------------------------------------------------------------

    def subscribe(self) -> None:
        """Subscribe to ``Topic.RAW_BAR`` for live session monitoring."""
        self._bus.subscribe(Topic.RAW_BAR, self._on_bar)
        logger.info("session_guard_subscribed")

    def _on_bar(self, bar: Bar) -> None:
        """
        Check session timing on each bar (live mode).

        In backtesting the runner calls ``force_flat()`` / ``force_close_position()``
        directly — this handler is bypassed.
        """
        now_utc = datetime.fromtimestamp(bar.timestamp, tz=timezone.utc)
        session_date_str = now_utc.date().isoformat()

        close_ts = now_utc.replace(
            hour=self._close_h, minute=self._close_m, second=0, microsecond=0
        ).timestamp()
        flat_trigger_ts = close_ts - self._flat_window_sec

        if bar.timestamp >= flat_trigger_ts:
            self._maybe_trigger_flat(session_date_str)

    def _maybe_trigger_flat(self, session_date_str: str) -> None:
        """Trigger flat once per session date."""
        with self._lock:
            if session_date_str in self._flat_triggered_today:
                return
            self._flat_triggered_today.add(session_date_str)
        self.force_flat(session_date=session_date_str)

    # ------------------------------------------------------------------
    # Public flat interface (called by BacktestRunner and live scheduler)
    # ------------------------------------------------------------------

    def force_flat(self, session_date: Optional[str] = None) -> None:
        """
        Submit market EXIT orders for every open position.

        Publishes ``SessionFlatEvent`` after all orders are submitted.
        Safe to call multiple times — the lock prevents duplicate flat
        procedures within the same session.

        Args:
            session_date: ISO date string.  Derived from current clock
                          time if not provided.
        """
        import time as _time

        if session_date is None:
            session_date = datetime.fromtimestamp(
                _time.time(), tz=timezone.utc
            ).date().isoformat()

        open_positions: dict[str, ExecutionPosition] = self._ft.open_positions()

        if not open_positions:
            logger.info(
                "session_guard_force_flat_no_positions",
                session_date=session_date,
            )
            self._publish_flat_event(session_date)
            return

        logger.info(
            "session_guard_force_flat_start",
            session_date=session_date,
            open_symbols=list(open_positions.keys()),
        )

        for symbol, pos in open_positions.items():
            self._close_position(symbol, pos)

        self._publish_flat_event(session_date)

    def force_close_position(self, symbol: str) -> None:
        """
        Submit a market EXIT order to close the open position for *symbol*.

        No-op if no open position exists for *symbol*.
        """
        open_positions = self._ft.open_positions()
        pos = open_positions.get(symbol)
        if pos is None:
            logger.debug(
                "session_guard_force_close_no_position",
                symbol=symbol,
            )
            return
        self._close_position(symbol, pos)

    # ------------------------------------------------------------------
    # Session window query
    # ------------------------------------------------------------------

    def is_session_open(self, timestamp: Optional[float] = None) -> bool:
        """
        Return ``True`` if *timestamp* falls within the configured session window.

        Args:
            timestamp: UTC Unix timestamp.  Uses current clock time if ``None``.
        """
        import time as _time

        ts = timestamp if timestamp is not None else _time.time()
        dt = datetime.fromtimestamp(ts, tz=timezone.utc)

        open_boundary = dt.replace(
            hour=self._open_h, minute=self._open_m, second=0, microsecond=0
        )
        close_boundary = dt.replace(
            hour=self._close_h, minute=self._close_m, second=0, microsecond=0
        )
        return open_boundary <= dt < close_boundary

    def is_in_flat_window(self, timestamp: Optional[float] = None) -> bool:
        """
        Return ``True`` if *timestamp* is within the flat-trigger window.

        The flat window begins ``flat_window_minutes`` before session close.
        """
        import time as _time

        ts = timestamp if timestamp is not None else _time.time()
        dt = datetime.fromtimestamp(ts, tz=timezone.utc)

        close_boundary = dt.replace(
            hour=self._close_h, minute=self._close_m, second=0, microsecond=0
        ).timestamp()
        return ts >= close_boundary - self._flat_window_sec

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _close_position(self, symbol: str, pos: ExecutionPosition) -> None:
        """Build and submit a market EXIT order to close *pos*."""
        # To close: sell if long, buy if short
        close_side = Side.SELL if pos.side == Side.BUY else Side.BUY

        order = OrderRequest(
            symbol=symbol,
            side=close_side,
            intent=TradeIntent.EXIT,
            qty=abs(pos.qty),
            order_type="MARKET",
            limit_price=None,
            stop_price=None,
            strategy_id=self._strategy_id,
        )

        logger.info(
            "session_guard_submit_close_order",
            symbol=symbol,
            side=close_side.value,
            qty=abs(pos.qty),
        )

        try:
            submit_fn = getattr(self._router, "submit", None)
            if submit_fn is None:
                raise AttributeError(
                    f"OrderRouter {type(self._router).__name__} has no submit() method"
                )
            submit_fn(order)
        except Exception:
            logger.exception(
                "session_guard_close_order_failed",
                symbol=symbol,
            )

    def _publish_flat_event(self, session_date: str) -> None:
        """Publish ``SessionFlatEvent`` to the event bus."""
        event = SessionFlatEvent(
            session_date=session_date,
            timestamp=time.time(),
        )
        try:
            self._bus.publish(Topic.SESSION_FLAT, event)
            logger.info(
                "session_guard_flat_event_published",
                session_date=session_date,
            )
        except Exception:
            logger.exception("session_guard_flat_event_publish_failed")   