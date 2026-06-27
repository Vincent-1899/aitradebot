"""
tests/conftest.py

Shared pytest fixtures for the intraday trading bot test suite.

Design notes
────────────
- TradeIntent is imported from intraday_bot.strategies.base_strategy
  (canonical Phase 7 location). It is also re-exported from intraday_bot.core.events,
  so both import paths resolve — but this file uses the strategies path
  directly to remain independent of the re-export shim.

- FillEvent / FillTracker: intraday_bot.execution.fill_tracker
- Side / Bar / OrderRequest / Topic: intraday_bot.core.events

- apply_fill() is the public alias for on_fill() added in the Phase 9
  compatibility patch. All fixtures call apply_fill(); property tests
  use getattr(ft, "apply_fill", None) or ft.on_fill as a safe fallback.

- No localStorage, no network calls, no broker connections required.
  All fixtures are fully in-memory and deterministic.
"""

from __future__ import annotations

import uuid
from typing import Optional
from unittest.mock import MagicMock

import pandas as pd
import pytest

from intraday_bot.core.event_bus import EventBus
from intraday_bot.core.events import Bar, OrderRequest, Side, Topic
from intraday_bot.backtesting.backtest_clock import BacktestClock
from intraday_bot.execution.fill_tracker import FillEvent, FillTracker
from intraday_bot.execution.order_manager import FillRecord, OrderManager
from intraday_bot.reporting.trade_journal import TradeJournal

# Canonical TradeIntent location — Phase 7 strategies layer.
# Also available via: from intraday_bot.core.events import TradeIntent (re-export shim).
from intraday_bot.strategies.base_strategy import TradeIntent


# ─────────────────────────────────────────────────────────────────────────────
# Time helpers
# ─────────────────────────────────────────────────────────────────────────────

# 2024-01-15 14:30:00 UTC  →  NYSE open for AAPL
BASE_TS: float = 1705329000.0
BAR_INTERVAL: int = 60  # seconds per bar


def make_ts(offset_bars: int = 0) -> float:
    """Return UTC timestamp offset by ``offset_bars * 60`` s from BASE_TS."""
    return BASE_TS + offset_bars * BAR_INTERVAL


# ─────────────────────────────────────────────────────────────────────────────
# Bar factories
# ─────────────────────────────────────────────────────────────────────────────


def make_bar(
    symbol: str = "AAPL",
    offset: int = 0,
    open_: float = 150.0,
    high: float = 151.0,
    low: float = 149.5,
    close: float = 150.5,
    volume: float = 10_000.0,
    vwap: Optional[float] = 150.25,
    resolution: int = 60,
) -> Bar:
    """Create a single canonical 1-minute Bar for testing."""
    return Bar(
        symbol=symbol,
        timestamp=make_ts(offset),
        open=open_,
        high=high,
        low=low,
        close=close,
        volume=volume,
        vwap=vwap,
        resolution=resolution,
    )


def make_bar_sequence(
    symbol: str = "AAPL",
    n: int = 20,
    base_price: float = 150.0,
    resolution: int = 60,
) -> list[Bar]:
    """
    Create a deterministic sequence of ``n`` bars with slight price variation.

    Price drifts ±0.10 per bar in a repeating (down, flat, up) pattern.
    Volume increases linearly to simulate a realistic session.
    """
    bars: list[Bar] = []
    price = base_price
    for i in range(n):
        price += (i % 3 - 1) * 0.10
        price = round(price, 4)
        bars.append(
            Bar(
                symbol=symbol,
                timestamp=make_ts(i),
                open=round(price, 2),
                high=round(price + 0.50, 2),
                low=round(price - 0.50, 2),
                close=round(price + 0.10, 2),
                volume=10_000.0 + i * 100.0,
                vwap=round(price + 0.05, 2),
                resolution=resolution,
            )
        )
    return bars


@pytest.fixture
def canonical_bar() -> Bar:
    """A single valid 1-minute bar for AAPL at BASE_TS."""
    return make_bar()


@pytest.fixture
def bar_sequence() -> list[Bar]:
    """20 sequential 1-minute bars for AAPL starting at BASE_TS."""
    return make_bar_sequence()


@pytest.fixture
def multi_symbol_bars() -> dict[str, list[Bar]]:
    """Bar sequences for two symbols (AAPL and MSFT) starting at BASE_TS."""
    return {
        "AAPL": make_bar_sequence("AAPL", n=10, base_price=150.0),
        "MSFT": make_bar_sequence("MSFT", n=10, base_price=300.0),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Clock fixtures
# ─────────────────────────────────────────────────────────────────────────────


@pytest.fixture
def backtest_clock() -> BacktestClock:
    """A BacktestClock initialised to BASE_TS (NYSE open, 2024-01-15)."""
    return BacktestClock(initial_time=BASE_TS)


# ─────────────────────────────────────────────────────────────────────────────
# Event bus fixtures
# ─────────────────────────────────────────────────────────────────────────────


@pytest.fixture
def event_bus() -> EventBus:
    """A fresh real EventBus instance for integration-level tests."""
    return EventBus()


@pytest.fixture
def mock_event_bus() -> MagicMock:
    """
    A MagicMock of EventBus for unit-level isolation.

    subscribe(), publish(), and unsubscribe() are individually mocked
    so call counts and arguments can be asserted.
    """
    bus = MagicMock(spec=EventBus)
    bus.subscribe = MagicMock()
    bus.publish = MagicMock()
    bus.unsubscribe = MagicMock()
    return bus


# ─────────────────────────────────────────────────────────────────────────────
# Execution fixtures
# ─────────────────────────────────────────────────────────────────────────────


@pytest.fixture
def fill_tracker() -> FillTracker:
    """A fresh FillTracker instance with no fills or open positions."""
    return FillTracker()


@pytest.fixture
def order_manager() -> OrderManager:
    """A fresh OrderManager instance with no managed orders."""
    return OrderManager()


# ─────────────────────────────────────────────────────────────────────────────
# FillEvent factory
# ─────────────────────────────────────────────────────────────────────────────


def make_fill_event(
    symbol: str = "AAPL",
    strategy_id: str = "test_strategy",
    side: Side = Side.BUY,
    intent: Optional[TradeIntent] = None,
    qty: float = 100.0,
    fill_price: float = 150.0,
    commission: float = 1.0,
    realised_pnl: float = 0.0,
    is_last_fill: bool = True,
    filled_at: Optional[float] = None,
) -> FillEvent:
    """
    Factory function for FillEvent test objects.

    Defaults model a standard BUY ENTER fill for 100 shares of AAPL
    at 150.00 with minimal commission and zero realised P&L (entry fill).

    Args:
        symbol:        Ticker symbol.
        strategy_id:   Strategy that generated the order.
        side:          BUY or SELL.
        intent:        TradeIntent enum value; defaults to ENTER.
        qty:           Fill quantity (always positive).
        fill_price:    Execution price.
        commission:    Broker commission for this fill.
        realised_pnl:  Realised P&L; typically 0 for ENTER, non-zero for EXIT.
        is_last_fill:  True if this fill completes the parent order.
        filled_at:     UTC Unix timestamp; defaults to BASE_TS.

    Returns:
        A fully constructed FillEvent dataclass instance.
    """
    return FillEvent(
        fill_id=str(uuid.uuid4()),
        order_id=str(uuid.uuid4()),
        symbol=symbol,
        strategy_id=strategy_id,
        side=side,
        intent=intent if intent is not None else TradeIntent.ENTER,
        qty=qty,
        fill_price=fill_price,
        commission=commission,
        realised_pnl=realised_pnl,
        is_last_fill=is_last_fill,
        filled_at=filled_at if filled_at is not None else BASE_TS,
    )


# ─────────────────────────────────────────────────────────────────────────────
# FillRecord factory
# ─────────────────────────────────────────────────────────────────────────────


def make_fill_record(
    price: float = 150.0,
    qty: float = 100.0,
    commission: float = 1.0,
    is_last: bool = True,
    filled_at: Optional[float] = None,
) -> FillRecord:
    """
    Factory function for FillRecord test objects.

    FillRecord is the OrderManager's internal representation of a
    single partial or complete fill against a ManagedOrder.
    """
    return FillRecord(
        fill_id=str(uuid.uuid4()),
        price=price,
        qty=qty,
        commission=commission,
        filled_at=filled_at if filled_at is not None else BASE_TS,
        is_last=is_last,
    )


# ─────────────────────────────────────────────────────────────────────────────
# OrderRequest factory
# ─────────────────────────────────────────────────────────────────────────────


def make_order_request(
    symbol: str = "AAPL",
    side: Side = Side.BUY,
    intent: Optional[TradeIntent] = None,
    qty: float = 100.0,
    order_type: str = "MARKET",
    limit_price: Optional[float] = None,
    strategy_id: str = "test_strategy",
) -> OrderRequest:
    """
    Factory function for OrderRequest test objects.

    Defaults model a standard BUY ENTER MARKET order for 100 shares
    of AAPL from test_strategy.

    Args:
        symbol:      Ticker symbol.
        side:        BUY or SELL.
        intent:      TradeIntent enum value; defaults to ENTER.
        qty:         Order quantity.
        order_type:  "MARKET", "LIMIT", or "STOP".
        limit_price: Required when order_type is "LIMIT".
        strategy_id: Originating strategy identifier.

    Returns:
        A fully constructed OrderRequest dataclass instance.
    """
    return OrderRequest(
        symbol=symbol,
        side=side,
        intent=intent if intent is not None else TradeIntent.ENTER,
        qty=qty,
        order_type=order_type,
        limit_price=limit_price,
        stop_price=None,
        strategy_id=strategy_id,
    )


@pytest.fixture
def order_request() -> OrderRequest:
    """A canonical BUY ENTER MARKET order for 100 shares of AAPL."""
    return make_order_request()


@pytest.fixture
def sell_order_request() -> OrderRequest:
    """A canonical SELL EXIT MARKET order for 100 shares of AAPL."""
    return make_order_request(side=Side.SELL, intent=TradeIntent.EXIT)


# ─────────────────────────────────────────────────────────────────────────────
# TradeJournal fixture
# ─────────────────────────────────────────────────────────────────────────────


@pytest.fixture
def trade_journal(tmp_path) -> TradeJournal:
    """
    A TradeJournal backed by a temporary SQLite file.

    The database file is created fresh for each test function and cleaned
    up automatically by pytest's tmp_path fixture.
    """
    db_path = str(tmp_path / "test_journal.db")
    return TradeJournal(db_path=db_path)


# ─────────────────────────────────────────────────────────────────────────────
# Feature DataFrame helper
# ─────────────────────────────────────────────────────────────────────────────


def make_feature_df(n: int = 20, symbol: str = "AAPL") -> pd.DataFrame:
    """
    Create a minimal feature DataFrame compatible with FeatureStore output.

    Columns match the feature set produced by TechnicalFeatureBuilder
    (Phase 3): timestamp, close, volume, ema_9, ema_21, rsi_14, atr_14, vwap.

    Uses a fixed numpy seed (42) for full determinism across test runs.

    Args:
        n:      Number of bars to generate.
        symbol: Ticker symbol (included for reference; not in the DataFrame).

    Returns:
        pd.DataFrame with ``n`` rows and 8 feature columns.
    """
    import numpy as np

    rng = np.random.default_rng(seed=42)
    prices = 150.0 + rng.normal(0, 0.5, n).cumsum()

    return pd.DataFrame(
        {
            "timestamp": [make_ts(i) for i in range(n)],
            "close": prices,
            "volume": [10_000.0 + i * 100.0 for i in range(n)],
            "ema_9": prices * 0.99,
            "ema_21": prices * 0.98,
            "rsi_14": rng.uniform(30.0, 70.0, n),
            "atr_14": rng.uniform(0.5, 2.0, n),
            "vwap": prices + rng.normal(0, 0.1, n),
        }
    )