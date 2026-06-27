"""Unit tests for BarAggregator."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from intraday_bot.core.events import Bar, Topic
from tests.conftest import BASE_TS, make_bar

try:
    from intraday_bot.data.bar_aggregator import BarAggregator
    HAS_BAR_AGG = True
except ImportError:
    HAS_BAR_AGG = False

pytestmark = pytest.mark.skipif(
    not HAS_BAR_AGG, reason="BarAggregator not available"
)


@pytest.fixture
def bus():
    return MagicMock()


@pytest.fixture
def aggregator(bus):
    return BarAggregator(event_bus=bus, resolution=60)


class TestBarAggregatorBasic:
    def test_single_tick_does_not_emit_bar(self, aggregator, bus):
        aggregator.on_tick(
            symbol="AAPL", price=150.0, qty=100.0, timestamp=BASE_TS
        )
        bus.publish.assert_not_called()

    def test_bar_emitted_after_resolution_boundary(self, aggregator, bus):
        # Tick 1: inside bar window
        aggregator.on_tick("AAPL", 150.0, 100.0, BASE_TS)
        # Tick 2: crosses into next bar window
        aggregator.on_tick("AAPL", 151.0, 200.0, BASE_TS + 61)
        bus.publish.assert_called_once()
        args = bus.publish.call_args
        assert args[0][0] == Topic.RAW_BAR

    def test_bar_ohlcv_computed_correctly(self, aggregator, bus):
        aggregator.on_tick("AAPL", 150.0, 100.0, BASE_TS)
        aggregator.on_tick("AAPL", 152.0, 200.0, BASE_TS + 30)
        aggregator.on_tick("AAPL", 149.0, 50.0, BASE_TS + 55)
        # Cross into next bar
        aggregator.on_tick("AAPL", 151.0, 10.0, BASE_TS + 62)
        bar: Bar = bus.publish.call_args[0][1]
        assert bar.open == pytest.approx(150.0)
        assert bar.high == pytest.approx(152.0)
        assert bar.low == pytest.approx(149.0)
        assert bar.volume == pytest.approx(350.0)

    def test_independent_symbol_tracking(self, aggregator, bus):
        aggregator.on_tick("AAPL", 150.0, 100.0, BASE_TS)
        aggregator.on_tick("MSFT", 300.0, 50.0, BASE_TS)
        aggregator.on_tick("AAPL", 151.0, 10.0, BASE_TS + 65)
        aggregator.on_tick("MSFT", 302.0, 10.0, BASE_TS + 65)
        assert bus.publish.call_count == 2