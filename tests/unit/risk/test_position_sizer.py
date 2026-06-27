"""Unit tests for PositionSizer."""

from __future__ import annotations

import pytest

try:
    from intraday_bot.risk.position_sizer import PositionSizer
    HAS_SIZER = True
except ImportError:
    HAS_SIZER = False

pytestmark = pytest.mark.skipif(
    not HAS_SIZER, reason="PositionSizer not available"
)


@pytest.fixture
def sizer():
    return PositionSizer(max_risk_pct=0.01, max_position_pct=0.05)


class TestPositionSizer:
    def test_basic_size_is_positive(self, sizer):
        qty = sizer.size(
            signal_confidence=0.8,
            atr=1.5,
            price=150.0,
            equity=100_000.0,
        )
        assert qty > 0.0

    def test_higher_confidence_yields_larger_size(self, sizer):
        low = sizer.size(0.3, atr=1.5, price=150.0, equity=100_000.0)
        high = sizer.size(0.9, atr=1.5, price=150.0, equity=100_000.0)
        assert high >= low

    def test_zero_atr_does_not_raise(self, sizer):
        qty = sizer.size(0.8, atr=0.0, price=150.0, equity=100_000.0)
        assert qty >= 0.0

    def test_size_does_not_exceed_max_position_pct(self, sizer):
        qty = sizer.size(1.0, atr=0.01, price=1.0, equity=100_000.0)
        notional = qty * 1.0
        assert notional <= 100_000.0 * 0.05 * 1.01  # allow small floating point margin

    def test_zero_equity_returns_zero(self, sizer):
        qty = sizer.size(0.8, atr=1.5, price=150.0, equity=0.0)
        assert qty == 0.0

    def test_size_is_non_negative(self, sizer):
        for conf in [0.0, 0.1, 0.5, 0.99, 1.0]:
            qty = sizer.size(conf, atr=1.0, price=100.0, equity=50_000.0)
            assert qty >= 0.0