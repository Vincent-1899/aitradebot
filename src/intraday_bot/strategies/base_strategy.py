"""
src/intraday_bot/strategies/base_strategy.py

Base strategy interface and shared strategy-layer enums.

TradeIntent is defined here (Phase 7) and re-exported via src.core.events
so all layers can import it from either path.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import Enum
from typing import Optional

# Import Bar and OrderRequest lazily to avoid circular imports at module load.
# They are only needed inside method signatures, not at class definition time.


class TradeIntent(str, Enum):
    """
    Semantic intent of an order.

    Used by execution, risk, and reporting layers to distinguish
    position-opening orders from position-closing or hedging orders.
    """
    ENTER = "ENTER"       # opening a new position
    EXIT = "EXIT"         # closing an existing position
    SCALE_IN = "SCALE_IN"   # adding to an existing position
    SCALE_OUT = "SCALE_OUT"  # reducing an existing position
    HEDGE = "HEDGE"       # risk-reducing hedge order


class BaseStrategy(ABC):
    """
    Abstract base class for all intraday strategies.

    All strategies must implement on_bar(). The remaining hooks are optional
    overrides — the default implementations are no-ops.

    Contract:
    - on_bar() may return an OrderRequest to submit a new order.
    - Returning None means no action this bar.
    - Strategies must not hold state across sessions (reset() is called
      by StrategyRouter at session end).
    - Strategies must not directly access the broker or fill tracker.
      All execution passes through the PreTradeGate → OrderRouter path.
    """

    def __init__(self, strategy_id: str) -> None:
        self.strategy_id = strategy_id

    @abstractmethod
    def on_bar(self, bar) -> Optional[object]:
        """
        Called on each new bar for symbols this strategy is subscribed to.

        Args:
            bar: Canonical Bar object.

        Returns:
            Optional[OrderRequest]: an order to submit, or None.
        """

    def on_signal(self, signal) -> Optional[object]:
        """
        Called when an ML SignalEvent is published for this strategy's symbols.

        Default: no-op. Override to act on scored signals.
        """
        return None

    def on_regime_change(self, regime) -> None:
        """
        Called when the RegimeClassifier emits a regime transition.

        Default: no-op. Override to adjust parameters per regime.
        """

    def on_sentiment_update(self, sentiment) -> None:
        """
        Called when the SentimentAggregator emits an updated score.

        Default: no-op. Override to incorporate sentiment into signal logic.
        """

    def reset(self) -> None:
        """
        Reset intra-session state at end of day.

        Called by StrategyRouter before each new session.
        Default: no-op. Override to clear running accumulators.
        """