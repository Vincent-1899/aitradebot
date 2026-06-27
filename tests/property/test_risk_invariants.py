"""
Property-based tests for critical trading invariants.

Uses Hypothesis to verify:
- PositionSizer never exceeds max notional exposure
- DrawdownBreaker always halts after threshold is exceeded
- FillTracker realised P&L is always finite and directionally correct

Import note:
  TradeIntent is imported from intraday_bot.strategies.base_strategy.
  FillEvent is imported from intraday_bot.execution.fill_tracker.
"""

from __future__ import annotations

import math
import uuid

import pytest

pytest.importorskip("hypothesis")

from hypothesis import assume, given, settings
from hypothesis import strategies as st

from intraday_bot.core.events import Side
from intraday_bot.execution.fill_tracker import FillEvent, FillTracker
from intraday_bot.strategies.base_strategy import TradeIntent
from tests.conftest import BASE_TS


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_fill(
    side: Side,
    intent: TradeIntent,
    qty: float,
    price: float,
    pnl: float = 0.0,
    ts_offset: float = 0.0,
) -> FillEvent:
    return FillEvent(
        fill_id=str(uuid.uuid4()),
        order_id=str(uuid.uuid4()),
        symbol="TEST",
        strategy_id="prop",
        side=side,
        intent=intent,
        qty=qty,
        fill_price=price,
        commission=0.0,
        realised_pnl=pnl,
        is_last_fill=True,
        filled_at=BASE_TS + ts_offset,
    )


# ---------------------------------------------------------------------------
# FillTracker: P&L must always be finite
# ---------------------------------------------------------------------------


@given(
    prices=st.lists(
        st.floats(
            min_value=1.0, max_value=1000.0,
            allow_nan=False, allow_infinity=False,
        ),
        min_size=2,
        max_size=20,
    ),
    qty=st.floats(
        min_value=1.0, max_value=10_000.0,
        allow_nan=False, allow_infinity=False,
    ),
)
@settings(max_examples=100)
def test_fill_tracker_pnl_is_finite(prices, qty):
    """Realised P&L must be finite after a matched ENTER + EXIT at any prices."""
    ft = FillTracker()

    # Use apply_fill if available; fall back to on_fill
    _fill = getattr(ft, "apply_fill", None) or ft.on_fill

    _fill(_make_fill(Side.BUY, TradeIntent.ENTER, qty, prices[0]))
    _fill(_make_fill(Side.SELL, TradeIntent.EXIT, qty, prices[-1], ts_offset=60.0))

    summary = ft.session_summary()
    pnl = summary["session_net_pnl"]
    assert math.isfinite(pnl), f"P&L not finite: {pnl}"


@given(
    entry=st.floats(min_value=1.0, max_value=500.0, allow_nan=False, allow_infinity=False),
    exit_=st.floats(min_value=1.0, max_value=500.0, allow_nan=False, allow_infinity=False),
    qty=st.floats(min_value=1.0, max_value=1000.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=100)
def test_fill_tracker_pnl_direction_correct(entry, exit_, qty):
    """
    Long trade P&L direction invariant:
      exit > entry  →  net_pnl > 0
      exit < entry  →  net_pnl < 0
    """
    assume(abs(exit_ - entry) > 0.01)
    ft = FillTracker()
    _fill = getattr(ft, "apply_fill", None) or ft.on_fill

    _fill(_make_fill(Side.BUY, TradeIntent.ENTER, qty, entry))
    _fill(_make_fill(Side.SELL, TradeIntent.EXIT, qty, exit_, ts_offset=60.0))

    summary = ft.session_summary()
    pnl = summary["session_net_pnl"]

    if exit_ > entry:
        assert pnl > 0, f"Expected profit: entry={entry}, exit={exit_}, pnl={pnl}"
    else:
        assert pnl < 0, f"Expected loss: entry={entry}, exit={exit_}, pnl={pnl}"


# ---------------------------------------------------------------------------
# DrawdownBreaker: must always halt above threshold
# ---------------------------------------------------------------------------


try:
    from intraday_bot.risk.drawdown_breaker import DrawdownBreaker
    from unittest.mock import MagicMock
    HAS_DD = True
except ImportError:
    HAS_DD = False


@pytest.mark.skipif(not HAS_DD, reason="DrawdownBreaker not available")
@given(
    loss=st.floats(
        min_value=1501.0,  # just above 1.5% of 100k = 1500.0
        max_value=50_000.0,
        allow_nan=False,
        allow_infinity=False,
    )
)
@settings(max_examples=50)
def test_drawdown_breaker_always_halts_above_threshold(loss):
    """Any single EXIT fill with loss > 1.5% of equity must trip DrawdownBreaker."""
    bus = MagicMock()
    breaker = DrawdownBreaker(
        event_bus=bus,
        max_daily_loss_pct=0.015,
        initial_equity=100_000.0,
    )
    _fill = getattr(breaker, "on_fill", None) or breaker.apply_fill
    _fill(
        _make_fill(
            Side.SELL,
            TradeIntent.EXIT,
            qty=100.0,
            price=100.0,
            pnl=-loss,
        )
    )
    assert breaker.is_halted(), f"Expected halt for loss={loss}"


# ---------------------------------------------------------------------------
# PositionSizer: notional must never exceed max_position_pct * equity
# ---------------------------------------------------------------------------


try:
    from intraday_bot.risk.position_sizer import PositionSizer
    HAS_SIZER = True
except ImportError:
    HAS_SIZER = False


@pytest.mark.skipif(not HAS_SIZER, reason="PositionSizer not available")
@given(
    confidence=st.floats(
        min_value=0.0, max_value=1.0,
        allow_nan=False, allow_infinity=False,
    ),
    atr=st.floats(
        min_value=0.01, max_value=10.0,
        allow_nan=False, allow_infinity=False,
    ),
    price=st.floats(
        min_value=1.0, max_value=1000.0,
        allow_nan=False, allow_infinity=False,
    ),
    equity=st.floats(
        min_value=10_000.0, max_value=10_000_000.0,
        allow_nan=False, allow_infinity=False,
    ),
)
@settings(max_examples=200)
def test_position_sizer_never_exceeds_max_notional(confidence, atr, price, equity):
    """
    Notional value (qty × price) must never exceed max_position_pct × equity.
    Allows 0.1% floating-point tolerance.
    """
    max_pct = 0.05
    tolerance = 1.001
    sizer = PositionSizer(max_risk_pct=0.01, max_position_pct=max_pct)
    qty = sizer.size(confidence, atr, price, equity)
    assert qty >= 0.0, f"Negative qty: {qty}"
    notional = qty * price
    max_notional = equity * max_pct * tolerance
    assert notional <= max_notional, (
        f"Notional {notional:.4f} > max {max_notional:.4f} "
        f"(conf={confidence:.3f}, atr={atr:.3f}, price={price:.2f}, equity={equity:.0f})"
    )


# ---------------------------------------------------------------------------
# Session flat invariant: no position may remain open after force_flat
# ---------------------------------------------------------------------------


try:
    from intraday_bot.risk.session_guard import SessionGuard
    HAS_GUARD = True
except ImportError:
    HAS_GUARD = False


@pytest.mark.skipif(
    not (HAS_GUARD and HAS_DD),
    reason="SessionGuard or DrawdownBreaker not available",
)
@given(
    n_positions=st.integers(min_value=0, max_value=5),
)
@settings(max_examples=30)
def test_session_guard_force_flat_leaves_no_open_positions(n_positions):
    """
    After force_flat(), FillTracker.open_positions() must be empty.
    Tests the invariant that session guard fully closes all positions.
    """
    from unittest.mock import MagicMock, call
    from intraday_bot.execution.fill_tracker import FillTracker

    ft = FillTracker()
    router = MagicMock()
    bus = MagicMock()

    guard = SessionGuard(
        fill_tracker=ft,
        order_router=router,
        event_bus=bus,
        session_open_utc_hour=14,
        session_open_utc_minute=30,
        session_close_utc_hour=20,
        session_close_utc_minute=0,
        flat_window_minutes=15,
    )

    # Simulate router.submit() actually closing positions in ft
    def fake_submit(order):
        # Mirror the close: if SELL EXIT, remove from ft._positions
        if order.symbol in ft._positions:
            del ft._positions[order.symbol]

    router.submit.side_effect = fake_submit

    # Open n synthetic positions
    symbols = [f"SYM{i}" for i in range(n_positions)]
    for sym in symbols:
        try:
            from intraday_bot.execution.fill_tracker import ExecutionPosition
            from collections import deque
            ft._positions[sym] = ExecutionPosition(
                symbol=sym, side=Side.BUY, qty=10.0,
                avg_entry=100.0, open_lots=deque([(100.0, 10.0)])
            )
        except ImportError:
            pass  # Skip position injection if ExecutionPosition not available

    guard.force_flat(session_date="2024-01-15")

    remaining = ft.open_positions()
    assert len(remaining) == 0, (
        f"Expected 0 open positions after force_flat, got {len(remaining)}: {list(remaining)}"
    )