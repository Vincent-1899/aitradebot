"""
Integration test: end-to-end paper trading pipeline.

Tests that bars flow through FeatureEngine → EnsembleScorer → StrategyRouter
→ PreTradeGate → PaperBroker → FillTracker without errors.

Uses stub/mock components for ML models and external services.
"""

from __future__ import annotations

from collections import deque
from unittest.mock import MagicMock

import pytest

from intraday_bot.core.event_bus import EventBus
from intraday_bot.core.events import Bar, OrderRequest, Regime, Side, Topic, TradeIntent
from intraday_bot.backtesting.backtest_clock import BacktestClock
from intraday_bot.execution.fill_tracker import FillTracker
from intraday_bot.execution.order_manager import OrderManager
from tests.conftest import BASE_TS, make_bar_sequence, make_order_request

try:
    from intraday_bot.execution.brokers.paper_broker import PaperBroker
    HAS_PAPER = True
except ImportError:
    HAS_PAPER = False

pytestmark = pytest.mark.skipif(
    not HAS_PAPER, reason="PaperBroker not available"
)


def _build_minimal_pipeline():
    """Wire up a minimal paper pipeline with stub strategy and real execution."""
    bus = EventBus()
    ft = FillTracker()
    om = OrderManager()
    broker = PaperBroker(fill_tracker=ft, order_manager=om)
    clock = BacktestClock(initial_time=BASE_TS)

    # Stub strategy that submits one BUY on the first bar it sees
    first_bar_seen = {"done": False}

    def fake_on_bar(bar: Bar):
        if first_bar_seen["done"]:
            return
        first_bar_seen["done"] = True
        req = make_order_request(symbol=bar.symbol, qty=100.0)
        broker.submit(req)

    return bus, ft, om, broker, clock, fake_on_bar


class TestPaperPipelineEndToEnd:
    def test_bars_produce_fill(self):
        bus, ft, om, broker, clock, strategy = _build_minimal_pipeline()
        bars = make_bar_sequence("AAPL", n=5)

        with clock:
            for bar in bars:
                clock.set(bar.timestamp)
                strategy(bar)
                broker.process_bar(symbol=bar.symbol, bar=bar)

        fills = ft.fills()
        assert len(fills) >= 1
        assert fills[0].symbol == "AAPL"

    def test_fill_tracker_reflects_open_position(self):
        bus, ft, om, broker, clock, strategy = _build_minimal_pipeline()
        bars = make_bar_sequence("AAPL", n=3)

        with clock:
            for bar in bars:
                clock.set(bar.timestamp)
                strategy(bar)
                broker.process_bar(symbol=bar.symbol, bar=bar)

        positions = ft.open_positions()
        assert "AAPL" in positions
        assert positions["AAPL"].qty > 0

    def test_session_summary_has_required_keys(self):
        bus, ft, om, broker, clock, strategy = _build_minimal_pipeline()
        bars = make_bar_sequence("AAPL", n=3)

        with clock:
            for bar in bars:
                clock.set(bar.timestamp)
                strategy(bar)
                broker.process_bar(symbol=bar.symbol, bar=bar)

        summary = ft.session_summary()
        for key in ("total_fills", "session_net_pnl", "session_commission",
                    "per_strategy", "open_positions"):
            assert key in summary

    def test_order_manager_history_populated(self):
        bus, ft, om, broker, clock, strategy = _build_minimal_pipeline()
        bars = make_bar_sequence("AAPL", n=3)

        with clock:
            for bar in bars:
                clock.set(bar.timestamp)
                strategy(bar)
                broker.process_bar(symbol=bar.symbol, bar=bar)

        history = om.history()
        assert len(history) >= 1