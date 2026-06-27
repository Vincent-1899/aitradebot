"""
src/core/events.py — Canonical event types and shared primitives.

All inter-module event dataclasses, enums, and topic definitions live here.

TradeIntent is defined in src.intraday_bot.strategies.base_strategy (Phase 7)
and re-exported here so that any layer (execution, risk, reporting, tests)
can import it from either path without creating circular dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class Topic(str, Enum):
    """EventBus topic identifiers."""
    RAW_TICK = "RAW_TICK"
    RAW_BAR = "RAW_BAR"
    NEWS_RAW = "NEWS_RAW"
    FEATURE_READY = "FEATURE_READY"
    SIGNAL = "SIGNAL"
    REGIME_UPDATE = "REGIME_UPDATE"
    SENTIMENT_UPDATE = "SENTIMENT_UPDATE"
    ORDER_SUBMITTED = "ORDER_SUBMITTED"
    ORDER_FILLED = "ORDER_FILLED"
    ORDER_CANCELLED = "ORDER_CANCELLED"
    RISK_EVENT = "RISK_EVENT"
    SESSION_FLAT = "SESSION_FLAT"
    DRAWDOWN_HALT = "DRAWDOWN_HALT"


class Side(str, Enum):
    """Order / position side."""
    BUY = "BUY"
    SELL = "SELL"


class Regime(str, Enum):
    """Market regime states used by RegimeClassifier."""
    TRENDING_BULL = "TRENDING_BULL"
    TRENDING_BEAR = "TRENDING_BEAR"
    MEAN_REVERTING = "MEAN_REVERTING"
    HIGH_VOLATILITY = "HIGH_VOLATILITY"
    LOW_VOLATILITY = "LOW_VOLATILITY"
    UNKNOWN = "UNKNOWN"


# ---------------------------------------------------------------------------
# Re-export TradeIntent from its canonical location (strategies layer).
#
# TradeIntent is defined in src.intraday_bot.strategies.base_strategy
# (Phase 7). It is re-exported here so that execution, risk, reporting,
# and test layers can import it from intraday_bot.core.events without circular imports.
#
# Both import paths are valid:
#   from intraday_bot.core.events import TradeIntent
#   from intraday_bot.strategies.base_strategy import TradeIntent
# ---------------------------------------------------------------------------

from intraday_bot.strategies.base_strategy import TradeIntent  # noqa: E402

__all__ = [
    "Topic",
    "Side",
    "Regime",
    "TradeIntent",
    "Bar",
    "Tick",
    "RawNewsEvent",
    "SentimentScore",
    "SignalEvent",
    "OrderRequest",
    "SessionFlatEvent",
    "DrawdownBreakerEvent",
]


# ---------------------------------------------------------------------------
# Market data events
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Bar:
    """Normalised OHLCV bar emitted by BarAggregator or HistoricalDataLoader."""
    symbol: str
    timestamp: float          # UTC Unix timestamp of bar close
    open: float
    high: float
    low: float
    close: float
    volume: float
    vwap: Optional[float]
    resolution: int           # bar width in seconds (e.g. 60 for 1-minute)


@dataclass(frozen=True)
class Tick:
    """Raw trade tick from market data feed."""
    symbol: str
    timestamp: float
    price: float
    qty: float
    side: Optional[Side] = None


# ---------------------------------------------------------------------------
# News and sentiment events
# ---------------------------------------------------------------------------


@dataclass
class RawNewsEvent:
    """Raw news article before NLP processing."""
    event_id: str
    symbol: Optional[str]
    headline: str
    body: str
    source: str
    published_at: float       # UTC Unix timestamp


@dataclass(frozen=True)
class SentimentScore:
    """Output of SentimentScorer for a single article."""
    symbol: Optional[str]
    score: float              # [-1.0, +1.0]: -1 very negative, +1 very positive
    confidence: float         # [0.0, 1.0]
    timestamp: float


# ---------------------------------------------------------------------------
# Signal events
# ---------------------------------------------------------------------------


@dataclass
class SignalEvent:
    """ML signal output published by EnsembleScorer."""
    symbol: str
    strategy_id: str
    direction: int            # +1 long, -1 short, 0 flat
    confidence: float         # [0.0, 1.0]
    regime: Regime
    timestamp: float
    model_scores: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Order events
# ---------------------------------------------------------------------------


@dataclass
class OrderRequest:
    """
    A strategy's request to submit an order.

    Created by strategies, validated by PreTradeGate, submitted to OrderRouter.
    """
    symbol: str
    side: Side
    intent: TradeIntent
    qty: float
    order_type: str           # "MARKET" | "LIMIT" | "STOP"
    strategy_id: str
    limit_price: Optional[float] = None
    stop_price: Optional[float] = None
    client_order_id: Optional[str] = None


# ---------------------------------------------------------------------------
# Session / risk events
# ---------------------------------------------------------------------------


@dataclass
class SessionFlatEvent:
    """Published by SessionGuard when all positions are closed at end of session."""
    session_date: str
    timestamp: float
    symbols_closed: list[str] = field(default_factory=list)


@dataclass
class DrawdownBreakerEvent:
    """Published by DrawdownBreaker when the daily loss limit is breached."""
    timestamp: float
    cumulative_loss: float
    threshold: float
    equity: float