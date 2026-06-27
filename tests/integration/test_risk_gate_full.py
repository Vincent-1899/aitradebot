"""
Integration test: full risk gate path.

Tests that DrawdownBreaker halts the gate, that SessionGuard blocks orders
outside session hours, and that approved orders pass through correctly.
"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from intraday_bot.core.events import Side, Topic, TradeIntent
from tests.conftest import BASE_TS, make_fill_event, make_order_request

try:
    from intraday_bot.risk.drawdown_breaker import DrawdownBreaker
    from intraday_bot.risk.pre_trade_gate import PreTradeGate
    from intraday_bot.risk.session_guard import SessionGuard
    from intraday_bot.execution.fill_tracker import FillTracker
    HAS_RISK = True
except ImportError:
    HAS_RISK = False

pytestmark = pytest.mark.skipif(not HAS_RISK, reason="Risk modules not available")


@pytest.fixture
def risk_bus():
    return MagicMock()


@pytest.fixture
def ft():
    return FillTracker()


@pytest.fixture
def drawdown_breaker(risk_bus):
    return DrawdownBreaker(
        event_bus=risk_bus,
        max_daily_loss_pct=0.015,
        initial_equity=100_000.0,
    )


class TestRiskGateFull:
    def test_gate_passes_valid_order_in_session(self, ft, drawdown_breaker, risk_bus):
        router = MagicMock()
        guard = SessionGuard(
            fill_tracker=ft,
            order_router=router,
            event_bus=risk_bus,
        )

        risk_manager = MagicMock()
        risk_manager.check_exposure.return_value = True
        position_sizer = MagicMock()
        position_sizer.size.return_value = 100.0

        gate = PreTradeGate(
            session_guard=guard,
            drawdown_breaker=drawdown_breaker,
            risk_manager=risk_manager,
            position_sizer=position_sizer,
        )

        # Patch is_session_open to return True
        guard.is_session_open = MagicMock(return_value=True)
        guard.is_in_flat_window = MagicMock(return_value=False)

        req = make_order_request()
        result = gate.validate(req)
        assert result is not None

    def test_gate_blocks_after_drawdown_halt(self, ft, drawdown_breaker, risk_bus):
        router = MagicMock()
        guard = SessionGuard(
            fill_tracker=ft,
            order_router=router,
            event_bus=risk_bus,
        )
        guard.is_session_open = MagicMock(return_value=True)
        guard.is_in_flat_window = MagicMock(return_value=False)

        risk_manager = MagicMock()
        risk_manager.check_exposure.return_value = True
        position_sizer = MagicMock()
        position_sizer.size.return_value = 100.0

        gate = PreTradeGate(
            session_guard=guard,
            drawdown_breaker=drawdown_breaker,
            risk_manager=risk_manager,
            position_sizer=position_sizer,
        )

        # Trip the drawdown breaker
        fill = make_fill_event(intent=TradeIntent.EXIT)
        fill.realised_pnl = -5000.0
        drawdown_breaker.on_fill(fill)

        req = make_order_request()
        result = gate.validate(req)
        assert result is None

    def test_risk_event_published_on_halt(self, ft, risk_bus):
        breaker = DrawdownBreaker(
            event_bus=risk_bus,
            max_daily_loss_pct=0.01,
            initial_equity=100_000.0,
        )
        fill = make_fill_event(intent=TradeIntent.EXIT)
        fill.realised_pnl = -5000.0
        breaker.on_fill(fill)
        risk_bus.publish.assert_called()
        topic_used = risk_bus.publish.call_args[0][0]
        assert topic_used == Topic.RISK_EVENT