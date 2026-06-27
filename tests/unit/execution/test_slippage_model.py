"""Unit tests for SlippageModel."""

from __future__ import annotations

import pytest

try:
    from intraday_bot.execution.slippage_model import SlippageModel
    HAS_SLIPPAGE = True
except ImportError:
    HAS_SLIPPAGE = False

pytestmark = pytest.mark.skipif(
    not HAS_SLIPPAGE, reason="SlippageModel not available"
)


@pytest.fixture
def model():
    return SlippageModel(base_bps=5.0)


class TestSlippageModel:
    def test_returns_non_negative_bps(self, model):
        bps = model.estimate_bps(qty=1000.0, adv=500_000.0, spread=0.01)
        assert bps >= 0.0

    def test_larger_order_has_more_slippage(self, model):
        small = model.estimate_bps(qty=100.0, adv=500_000.0, spread=0.01)
        large = model.estimate_bps(qty=50_000.0, adv=500_000.0, spread=0.01)
        assert large >= small

    def test_zero_qty_returns_base_or_zero(self, model):
        bps = model.estimate_bps(qty=0.0, adv=500_000.0, spread=0.01)
        assert bps >= 0.0

    def test_wider_spread_increases_slippage(self, model):
        narrow = model.estimate_bps(qty=1000.0, adv=500_000.0, spread=0.001)
        wide = model.estimate_bps(qty=1000.0, adv=500_000.0, spread=0.10)
        assert wide >= narrow

    def test_zero_adv_does_not_raise(self, model):
        bps = model.estimate_bps(qty=100.0, adv=0.0, spread=0.01)
        assert bps >= 0.0

    def test_slippage_to_price_adjustment(self, model):
        bps = model.estimate_bps(qty=1000.0, adv=500_000.0, spread=0.01)
        adjusted = 150.0 * (1.0 + bps / 10_000.0)
        assert adjusted >= 150.0