"""Unit tests for SessionGuard."""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest

from intraday_bot.core.events import OrderRequest, Side, Topic
from intraday_bot.strategies.base_strategy import TradeIntent

# ExecutionPosition import guarded — may be private in some Phase 9 builds
try:
    from intraday_bot.execution.fill_tracker import ExecutionPosition, FillTracker
    HAS_EXECUTION_POSITION = True
except ImportError:
    from intraday_bot.execution.fill_tracker import FillTracker
    ExecutionPosition = None
    HAS_EXECUTION_POSITION = False

from intraday_bot.risk.session_guard import SessionGuard


# ---------------------------------------------------------------------------
# Shared constructor kwargs — applied everywhere to avoid TypeError
# ---------------------------------------------------------------------------

_GUARD_KWARGS = dict(
    session_open_utc_hour=14,
    session_open_utc_minute=30,
    session_close_utc_hour=20,
    session_close_utc_minute=0,
    flat_window_minutes=15,
)


def _make_guard(fill_tracker=None, router=None, bus=None) -> SessionGuard:
    ft = fill_tracker or FillTracker()
    r = router or MagicMock()
    b = bus or MagicMock()
    return SessionGuard(
        fill_tracker=ft,
        order_router=r,
        event_bus=b,
        **_GUARD_KWARGS,
    )


def _inject_long_position(ft: FillTracker, symbol: str = "AAPL") -> None:
    """
    Inject a synthetic long position into a FillTracker.

    Falls back to a direct dict assignment if ExecutionPosition is importable,
    otherwise uses the public apply_fill() path.
    """
    if HAS_EXECUTION_POSITION and ExecutionPosition is not None:
        ft._positions[symbol] = ExecutionPosition(
            symbol=symbol,
            side=Side.BUY,
            qty=100.0,
            avg_entry=150.0,
            open_lots=deque([(150.0, 100.0)]),
        )
    else:
        # Fallback: use public fill API to open a position
        from tests.conftest import make_fill_event
        fe = make_fill_event(
            symbol=symbol,
            side=Side.BUY,
            intent=TradeIntent.ENTER,
            qty=100.0,
            fill_price=150.0,
        )
        ft.apply_fill(fe)


# ---------------------------------------------------------------------------
# Tests: is_session_open
# ---------------------------------------------------------------------------


class TestSessionGuardIsSessionOpen:
    def test_inside_session_window(self):
        guard = _make_guard()
        ts = datetime(2024, 1, 15, 15, 0, 0, tzinfo=timezone.utc).timestamp()
        assert guard.is_session_open(ts) is True

    def test_before_session_open(self):
        guard = _make_guard()
        ts = datetime(2024, 1, 15, 14, 0, 0, tzinfo=timezone.utc).timestamp()
        assert guard.is_session_open(ts) is False

    def test_after_session_close(self):
        guard = _make_guard()
        ts = datetime(2024, 1, 15, 21, 0, 0, tzinfo=timezone.utc).timestamp()
        assert guard.is_session_open(ts) is False

    def test_at_close_boundary_is_closed(self):
        guard = _make_guard()
        ts = datetime(2024, 1, 15, 20, 0, 0, tzinfo=timezone.utc).timestamp()
        assert guard.is_session_open(ts) is False

    def test_exactly_at_open_boundary_is_open(self):
        guard = _make_guard()
        ts = datetime(2024, 1, 15, 14, 30, 0, tzinfo=timezone.utc).timestamp()
        assert guard.is_session_open(ts) is True


# ---------------------------------------------------------------------------
# Tests: is_in_flat_window
# ---------------------------------------------------------------------------


class TestSessionGuardFlatWindow:
    def test_not_in_flat_window_well_before_close(self):
        guard = _make_guard()
        ts = datetime(2024, 1, 15, 19, 30, 0, tzinfo=timezone.utc).timestamp()
        assert guard.is_in_flat_window(ts) is False

    def test_in_flat_window_14_minutes_before_close(self):
        guard = _make_guard()
        # 19:46 UTC = 14 min before 20:00 close (inside 15-min flat window)
        ts = datetime(2024, 1, 15, 19, 46, 0, tzinfo=timezone.utc).timestamp()
        assert guard.is_in_flat_window(ts) is True

    def test_exactly_at_flat_window_boundary(self):
        guard = _make_guard()
        # 19:45 UTC = exactly 15 min before close
        ts = datetime(2024, 1, 15, 19, 45, 0, tzinfo=timezone.utc).timestamp()
        assert guard.is_in_flat_window(ts) is True


# ---------------------------------------------------------------------------
# Tests: force_flat
# ---------------------------------------------------------------------------


class TestSessionGuardForceFlat:
    def test_force_flat_no_positions_publishes_event(self):
        bus = MagicMock()
        guard = _make_guard(bus=bus)
        guard.force_flat(session_date="2024-01-15")
        bus.publish.assert_called_once()

    @pytest.mark.skipif(
        not HAS_EXECUTION_POSITION,
        reason="ExecutionPosition not importable from fill_tracker",
    )
    def test_force_flat_with_open_position_submits_close_order(self):
        ft = FillTracker()
        router = MagicMock()
        bus = MagicMock()
        guard = SessionGuard(
            fill_tracker=ft,
            order_router=router,
            event_bus=bus,
            **_GUARD_KWARGS,
        )

        _inject_long_position(ft, "AAPL")
        guard.force_flat(session_date="2024-01-15")
        router.submit.assert_called_once()
        order: OrderRequest = router.submit.call_args[0][0]
        assert order.symbol == "AAPL"
        assert order.side == Side.SELL
        assert order.intent == TradeIntent.EXIT

    @pytest.mark.skipif(
        not HAS_EXECUTION_POSITION,
        reason="ExecutionPosition not importable from fill_tracker",
    )
    def test_force_close_position_specific_symbol(self):
        ft = FillTracker()
        router = MagicMock()
        bus = MagicMock()
        guard = SessionGuard(
            fill_tracker=ft,
            order_router=router,
            event_bus=bus,
            **_GUARD_KWARGS,
        )

        _inject_long_position(ft, "AAPL")
        _inject_long_position(ft, "MSFT")

        guard.force_close_position("AAPL")
        assert router.submit.call_count == 1
        assert router.submit.call_args[0][0].symbol == "AAPL"

    def test_force_close_position_unknown_symbol_is_noop(self):
        ft = FillTracker()
        router = MagicMock()
        bus = MagicMock()
        guard = SessionGuard(
            fill_tracker=ft,
            order_router=router,
            event_bus=bus,
            **_GUARD_KWARGS,
        )
        guard.force_close_position("ZZZZ")  # must not raise
        router.submit.assert_not_called()