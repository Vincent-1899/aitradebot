"""Unit tests for PreTradeGate."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from intraday_bot.core.events import Side
from intraday_bot.strategies.base_strategy import TradeIntent
from tests.conftest import make_order_request

try:
    from intraday_bot.risk.pre_trade_gate import PreTradeGate
    HAS_GATE = True
except ImportError:
    HAS_GATE = False

pytestmark = pytest.mark.skipif(not HAS_GATE, reason="PreTradeGate not available")


def make_gate(halted=False, session_open=True, exposure_ok=True):
    """Build a PreTradeGate with controllable mock sub-components."""
    session_guard = MagicMock()
    session_guard.is_session_open.return_value = session_open
    session_guard.is_in_flat_window.return_value = False

    drawdown_breaker = MagicMock()
    drawdown_breaker.is_halted.return_value = halted

    risk_manager = MagicMock()
    risk_manager.check_exposure.return_value = exposure_ok

    position_sizer = MagicMock()
    position_sizer.size.return_value = 100.0

    return PreTradeGate(
        session_guard=session_guard,
        drawdown_breaker=drawdown_breaker,
        risk_manager=risk_manager,
        position_sizer=position_sizer,
    )


class TestPreTradeGate:
    def test_valid_order_passes(self):
        gate = make_gate()
        result = gate.validate(make_order_request())
        assert result is not None

    def test_order_blocked_when_session_closed(self):
        gate = make_gate(session_open=False)
        result = gate.validate(make_order_request())
        assert result is None

    def test_order_blocked_when_drawdown_halted(self):
        gate = make_gate(halted=True)
        result = gate.validate(make_order_request())
        assert result is None

    def test_order_blocked_when_exposure_exceeded(self):
        gate = make_gate(exposure_ok=False)
        result = gate.validate(make_order_request())
        assert result is None

    def test_order_blocked_in_flat_window(self):
        gate = make_gate()
        # Manually override flat window to True
        gate._session_guard.is_in_flat_window.return_value = True
        result = gate.validate(make_order_request())
        assert result is None

    def test_approved_order_preserves_symbol(self):
        gate = make_gate()
        result = gate.validate(make_order_request(symbol="TSLA"))
        assert result is not None
        assert result.symbol == "TSLA"

    def test_approved_order_preserves_side(self):
        gate = make_gate()
        result = gate.validate(make_order_request(side=Side.SELL, intent=TradeIntent.EXIT))
        assert result is not None
        assert result.side == Side.SELL