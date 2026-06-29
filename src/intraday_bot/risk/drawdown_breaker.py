"""
DrawdownBreaker — monitors intraday P&L and halts new entries on threshold breach.

Tracked metrics
───────────────
- ``session_realized_pnl``:   Cumulative realised P&L since session start.
- ``session_peak_pnl``:       Peak of (realised + unrealised) P&L this session.
- ``current_unrealized_pnl``: Most recent unrealised P&L snapshot (updated
                               by the execution layer on each bar).

Breaker conditions
──────────────────
1. Absolute daily loss limit:
   session_realized_pnl < -abs(max_daily_loss)
   → halt new entries for the remainder of the session.

2. Drawdown from peak:
   (realised + unrealised) < session_peak_pnl - max_drawdown_from_peak
   → halt new entries.

3. Consecutive losing trades:
   count of consecutive realised losses >= max_consecutive_losses
   → halt new entries.

When any condition is breached:
  - ``is_halted()`` returns ``(True, reason_string)``.
  - A ``DrawdownBreakerEvent`` is published on ``Topic.RISK_EVENT`` — NOT
    on ``Topic.ORDER_SUBMITTED`` — to avoid type-confusion in Phase 9
    order consumers.

Reset
─────
  ``reset_for_new_session()`` clears all intraday state.
  Individual metrics are inspectable via ``snapshot()``.

Thread safety
─────────────
All state mutations are protected by a ``threading.Lock``.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

import structlog

from intraday_bot.core.event_bus import EventBus
from intraday_bot.core.events import Topic

logger: structlog.BoundLogger = structlog.get_logger(__name__)

_DEFAULT_MAX_DAILY_LOSS: float = 500.0
_DEFAULT_MAX_DRAWDOWN_FROM_PEAK: float = 300.0
_DEFAULT_MAX_CONSECUTIVE_LOSSES: int = 4


@dataclass(frozen=True)
class DrawdownBreakerEvent:
    """
    Published on ``Topic.RISK_EVENT`` when the breaker trips.

    This event is on a dedicated risk topic — NOT ``Topic.ORDER_SUBMITTED``
    — so Phase 9 order consumers do not need to type-check for risk events.

    Attributes:
        triggered_at:         UTC datetime of the breach.
        reason:               Which condition was breached.
        session_realized_pnl: Realized P&L at the time of breach.
        peak_pnl:             Intraday peak P&L at time of breach.
        drawdown_from_peak:   Current drawdown from peak at time of breach.
    """
    triggered_at: datetime
    reason: str
    session_realized_pnl: float
    peak_pnl: float
    drawdown_from_peak: float


class DrawdownBreaker:
    """
    Intraday P&L monitor that halts new entries on threshold breach.
    """

    def __init__(
        self,
        event_bus: EventBus,
        max_daily_loss_pct: float = 0.015,
        initial_equity: float = 100_000.0,
        max_drawdown_from_peak: Optional[float] = None,
        max_consecutive_losses: Optional[int] = _DEFAULT_MAX_CONSECUTIVE_LOSSES,
    ) -> None:
        self._bus = event_bus
        self._initial_equity = max(0.0, float(initial_equity))
        self._max_daily_loss_pct = max(0.0, float(max_daily_loss_pct))
        self._max_daily_loss = self._initial_equity * self._max_daily_loss_pct
        self._max_drawdown_from_peak = (
            self._max_daily_loss
            if max_drawdown_from_peak is None
            else abs(max_drawdown_from_peak)
        )
        self._max_consecutive_losses = max_consecutive_losses
        self._lock = threading.Lock()
        self._session_realized_pnl: float = 0.0
        self._session_peak_pnl: float = 0.0
        self._current_unrealized_pnl: float = 0.0
        self._consecutive_losses: int = 0
        self._halted: bool = False
        self._halt_reason: str = ""
        logger.info(
            "drawdown_breaker_created",
            max_daily_loss_pct=self._max_daily_loss_pct,
            initial_equity=self._initial_equity,
            max_daily_loss=self._max_daily_loss,
            max_drawdown_from_peak=self._max_drawdown_from_peak,
            max_consecutive_losses=max_consecutive_losses,
        )

    def on_fill(self, fill) -> None:
        intent = getattr(fill, "intent", None)
        if getattr(intent, "name", None) != "EXIT":
            return

        realized_pnl = getattr(fill, "realised_pnl", None)
        if realized_pnl is None:
            realized_pnl = getattr(fill, "realized_pnl", 0.0)

        self.record_trade_pnl(float(realized_pnl))

    def is_halted(self) -> bool:
        """Return whether new entries are currently halted."""
        with self._lock:
            return self._halted

    def halt_status(self) -> tuple[bool, str]:
        """Return halted flag plus textual reason."""
        with self._lock:
            return self._halted, self._halt_reason

    def reset(self) -> None:
        self.reset_for_new_session()

    def reset_for_new_session(self) -> None:
        """Reset all intraday state for a new session."""
        with self._lock:
            self._session_realized_pnl = 0.0
            self._session_peak_pnl = 0.0
            self._current_unrealized_pnl = 0.0
            self._consecutive_losses = 0
            self._halted = False
            self._halt_reason = ""
        logger.info("drawdown_breaker_reset_for_new_session")
    # ------------------------------------------------------------------
    # Update interface (called by execution layer)
    # ------------------------------------------------------------------

    def record_trade_pnl(self, realized_pnl: float) -> None:
        """
        Record the realised P&L of a closed trade.

        Called by the execution layer after each position close.
        Updates the consecutive loss counter and checks all breaker conditions.
        """
        with self._lock:
            if self._halted:
                return
            self._session_realized_pnl += realized_pnl
            if realized_pnl < 0:
                self._consecutive_losses += 1
            else:
                self._consecutive_losses = 0
            combined = self._session_realized_pnl + self._current_unrealized_pnl
            if combined > self._session_peak_pnl:
                self._session_peak_pnl = combined
            reason = self._evaluate_conditions_locked()

        if reason:
            self._trip(reason)

    def update_unrealized_pnl(self, unrealized_pnl: float) -> None:
        """
        Update the current unrealised P&L snapshot.

        Called by the execution layer on each bar (mark-to-market).
        Triggers the drawdown-from-peak check.
        """
        with self._lock:
            if self._halted:
                return
            self._current_unrealized_pnl = unrealized_pnl
            combined = self._session_realized_pnl + unrealized_pnl
            if combined > self._session_peak_pnl:
                self._session_peak_pnl = combined
            reason = self._evaluate_conditions_locked()

        if reason:
            self._trip(reason)

    # ------------------------------------------------------------------
    # Query interface (called by PreTradeGate)
    # ------------------------------------------------------------------

    

    # ------------------------------------------------------------------
    # Maintenance
    # ------------------------------------------------------------------

    def reset_for_new_session(self) -> None:
        """Reset all intraday state for a new session."""
        with self._lock:
            self._session_realized_pnl = 0.0
            self._session_peak_pnl = 0.0
            self._current_unrealized_pnl = 0.0
            self._consecutive_losses = 0
            self._halted = False
            self._halt_reason = ""
        logger.info("drawdown_breaker_reset_for_new_session")

    def snapshot(self) -> dict:
        """Return current state dict for the Phase 10 reporting layer."""
        with self._lock:
            combined = self._session_realized_pnl + self._current_unrealized_pnl
            return {
                "session_realized_pnl": round(self._session_realized_pnl, 4),
                "current_unrealized_pnl": round(self._current_unrealized_pnl, 4),
                "combined_pnl": round(combined, 4),
                "session_peak_pnl": round(self._session_peak_pnl, 4),
                "drawdown_from_peak": round(
                    self._session_peak_pnl - combined, 4
                ),
                "consecutive_losses": self._consecutive_losses,
                "halted": self._halted,
                "halt_reason": self._halt_reason,
            }

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _evaluate_conditions_locked(self) -> Optional[str]:
        """
        Check all breaker conditions.

        MUST be called while ``self._lock`` is held.

        Returns a reason string if any condition is breached, ``None``
        otherwise.  Does NOT set ``_halted`` — the caller handles that via
        ``_trip()``.
        """
        combined = self._session_realized_pnl + self._current_unrealized_pnl
        drawdown = self._session_peak_pnl - combined

        if self._session_realized_pnl < -self._max_daily_loss:
            return (
                f"daily_loss_limit_breached|"
                f"realized={self._session_realized_pnl:.2f}|"
                f"limit={-self._max_daily_loss:.2f}"
            )
        if drawdown > self._max_drawdown_from_peak:
            return (
                f"drawdown_from_peak_breached|"
                f"drawdown={drawdown:.2f}|"
                f"limit={self._max_drawdown_from_peak:.2f}"
            )
        if (
            self._max_consecutive_losses is not None
            and self._consecutive_losses >= self._max_consecutive_losses
        ):
            return (
                f"consecutive_losses_breached|"
                f"count={self._consecutive_losses}|"
                f"limit={self._max_consecutive_losses}"
            )
        return None

    def _trip(self, reason: str) -> None:
        """
        Set the halted flag, log the breach, and publish ``DrawdownBreakerEvent``.

        Called outside the lock.  Re-checks ``_halted`` under lock for
        idempotency — two concurrent callers can only trip once.
        """
        with self._lock:
            if self._halted:
                return
            self._halted = True
            self._halt_reason = reason
            snap_realized = self._session_realized_pnl
            snap_peak = self._session_peak_pnl
            snap_combined = self._session_realized_pnl + self._current_unrealized_pnl

        snap_drawdown = snap_peak - snap_combined

        logger.warning(
            "drawdown_breaker_halted",
            reason=reason,
            session_realized_pnl=snap_realized,
            peak_pnl=snap_peak,
            drawdown_from_peak=snap_drawdown,
        )

        event = DrawdownBreakerEvent(
            triggered_at=datetime.now(tz=timezone.utc),
            reason=reason,
            session_realized_pnl=round(snap_realized, 4),
            peak_pnl=round(snap_peak, 4),
            drawdown_from_peak=round(snap_drawdown, 4),
        )
        try:
            # Publish on dedicated RISK_EVENT topic, not ORDER_SUBMITTED,
            # so Phase 9 order consumers do not need to type-check for this.
            self._bus.publish(Topic.RISK_EVENT, event)
        except Exception:
            logger.exception("drawdown_breaker_publish_failed")