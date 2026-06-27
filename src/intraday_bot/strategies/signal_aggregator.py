"""
SignalAggregator — collects OrderRequest objects from strategies and exposes
them to the Phase 8 risk layer.

Responsibilities:
  - Receives ``OrderRequest`` objects from the ``StrategyRouter``.
  - Stores them in a thread-safe FIFO queue with a consistent ``maxlen``.
  - Provides ``drain()`` for the risk layer to consume all pending requests.
  - Provides ``drain_by_symbol(symbol)`` for per-symbol consumption.
  - Deduplicates ENTER/SCALE/REDUCE requests within ``dedup_window_seconds``.
    EXIT intents bypass deduplication and are always forwarded.
  - Exposes ``statistics()`` for the reporting layer (Phase 10).

Design boundary:
  The aggregator does NOT validate, size, or approve requests.  That is
  the ``PreTradeRiskGate``'s (Phase 8) exclusive responsibility.

Thread safety:
  ``submit()`` may be called from the EventBus dispatch thread.
  ``drain()`` is called from the risk layer thread.
  All mutations are protected by a single ``threading.Lock``.
"""

from __future__ import annotations

import time
import threading
from collections import deque
from dataclasses import dataclass
from typing import Optional

import structlog

from intraday_bot.strategies.base_strategy import OrderRequest, TradeIntent

logger: structlog.BoundLogger = structlog.get_logger(__name__)

_DEFAULT_DEDUP_WINDOW: float = 5.0
_DEFAULT_MAX_QUEUE: int = 500


@dataclass(frozen=True)
class _DedupeKey:
    """Composite key for deduplication of non-EXIT intents."""
    strategy_id: str
    symbol: str
    intent: TradeIntent
    side: str   # Side.value — string-typed for safe hashing


class SignalAggregator:
    """
    Thread-safe ``OrderRequest`` queue with deduplication.

    The internal queue is a bounded ``deque`` with ``maxlen`` set at
    construction time.  This is the single authoritative bound — no manual
    length checks are performed on ``submit()``.  When the deque is full,
    Python automatically discards the oldest entry on ``append()``.

    Args:
        dedup_window_seconds: Suppression window for duplicate
                              (strategy_id, symbol, intent, side) keys.
        max_queue_size:       Maximum pending requests before the oldest is
                              silently discarded on overflow.
    """

    def __init__(
        self,
        dedup_window_seconds: float = _DEFAULT_DEDUP_WINDOW,
        max_queue_size: int = _DEFAULT_MAX_QUEUE,
    ) -> None:
        self._dedup_window = dedup_window_seconds
        self._max_queue = max_queue_size
        # Consistent maxlen declared at construction — single source of truth
        self._queue: deque[OrderRequest] = deque(maxlen=max_queue_size)
        self._dedup_cache: dict[_DedupeKey, float] = {}
        self._lock = threading.Lock()
        self._total_submitted: int = 0
        self._total_deduplicated: int = 0
        self._total_drained: int = 0
        logger.info(
            "signal_aggregator_created",
            dedup_window_seconds=dedup_window_seconds,
            max_queue_size=max_queue_size,
        )

    # ------------------------------------------------------------------
    # Write interface (called by StrategyRouter)
    # ------------------------------------------------------------------

    def submit(self, request: OrderRequest) -> bool:
        """
        Submit an ``OrderRequest`` to the aggregation queue.

        EXIT intents bypass deduplication and are always accepted.
        ENTER/SCALE/REDUCE intents are suppressed if an identical key was
        submitted within ``dedup_window_seconds``.

        Args:
            request: ``OrderRequest`` from a strategy.

        Returns:
            ``True`` if accepted; ``False`` if deduplicated and dropped.
        """
        now = time.time()

        with self._lock:
            self._total_submitted += 1
            self._prune_dedup_cache(now)

            if request.intent != TradeIntent.EXIT:
                key = _DedupeKey(
                    strategy_id=request.strategy_id,
                    symbol=request.symbol,
                    intent=request.intent,
                    side=request.side.value,
                )
                if key in self._dedup_cache:
                    self._total_deduplicated += 1
                    logger.debug(
                        "signal_aggregator_deduplicated",
                        strategy_id=request.strategy_id,
                        symbol=request.symbol,
                        intent=request.intent.value,
                        side=request.side.value,
                    )
                    return False
                self._dedup_cache[key] = now

            # deque(maxlen=N) silently discards the oldest item on overflow —
            # this is the intended behaviour and requires no explicit guard.
            self._queue.append(request)

        logger.debug(
            "signal_aggregator_accepted",
            strategy_id=request.strategy_id,
            symbol=request.symbol,
            intent=request.intent.value,
            side=request.side.value,
            signal_score=request.signal_score,
        )
        return True

    # ------------------------------------------------------------------
    # Read interface (called by Phase 8 risk layer)
    # ------------------------------------------------------------------

    def drain(self) -> list[OrderRequest]:
        """
        Consume and return all pending ``OrderRequest`` objects in FIFO order.

        Clears the internal queue.  Thread-safe.
        """
        with self._lock:
            requests = list(self._queue)
            self._queue.clear()
            self._total_drained += len(requests)

        if requests:
            logger.debug("signal_aggregator_drained", count=len(requests))
        return requests

    def drain_by_symbol(self, symbol: str) -> list[OrderRequest]:
        """
        Consume and return pending requests for *symbol* only.

        Requests for other symbols remain in the queue.  The remaining
        items are re-inserted into the same bounded deque, preserving
        the ``maxlen`` constraint that was set at construction.
        """
        with self._lock:
            matched: list[OrderRequest] = []
            remaining: list[OrderRequest] = []
            for r in self._queue:
                (matched if r.symbol == symbol else remaining).append(r)

            # Rebuild with same maxlen — no inconsistency
            self._queue = deque(remaining, maxlen=self._max_queue)
            self._total_drained += len(matched)

        if matched:
            logger.debug(
                "signal_aggregator_drained_by_symbol",
                symbol=symbol,
                count=len(matched),
            )
        return matched

    def peek(self) -> list[OrderRequest]:
        """
        Return all pending requests without consuming them.

        Used by the dashboard API (Phase 10) to display pending intents.
        """
        with self._lock:
            return list(self._queue)

    def pending_count(self) -> int:
        """Return the number of requests currently in the queue."""
        with self._lock:
            return len(self._queue)

    def pending_count_by_symbol(self, symbol: str) -> int:
        """Return the number of pending requests for *symbol*."""
        with self._lock:
            return sum(1 for r in self._queue if r.symbol == symbol)

    def statistics(self) -> dict:
        """
        Return aggregate statistics for the reporting layer (Phase 10).

        Returns:
            Dict with keys: ``total_submitted``, ``total_deduplicated``,
            ``total_drained``, ``pending``, ``dedup_cache_size``.
        """
        with self._lock:
            return {
                "total_submitted": self._total_submitted,
                "total_deduplicated": self._total_deduplicated,
                "total_drained": self._total_drained,
                "pending": len(self._queue),
                "dedup_cache_size": len(self._dedup_cache),
            }

    def reset(self) -> None:
        """Clear queue and all state. Used between backtest runs."""
        with self._lock:
            self._queue.clear()
            self._dedup_cache.clear()
            self._total_submitted = 0
            self._total_deduplicated = 0
            self._total_drained = 0
        logger.info("signal_aggregator_reset")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _prune_dedup_cache(self, now: float) -> None:
        """Remove expired entries from the dedup cache. Called under lock."""
        expired = [
            k for k, ts in self._dedup_cache.items()
            if now - ts > self._dedup_window
        ]
        for k in expired:
            del self._dedup_cache[k]