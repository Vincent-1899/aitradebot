"""
Abstract base class for all market data adapters.

Every broker/exchange integration (Alpaca, IBKR, Binance, etc.) must subclass
``BaseMarketAdapter`` and implement the four abstract methods:

    connect()     — Establish the connection to the data provider.
    subscribe()   — Subscribe to market data for a list of symbols.
    unsubscribe() — Remove subscriptions for a list of symbols.
    disconnect()  — Gracefully close the connection.

The ``stream()`` method is an optional async-generator interface for adapters
that prefer pull semantics over callbacks.  Adapters that push events via
callbacks (the default model in this system) should NOT override it — the base
class raises ``NotImplementedError`` as a plain async method (not a generator)
so callers receive the exception immediately on ``await``.

Data flow contract (push model):
  1. ``await adapter.connect()``           — raises ``DataFeedError`` on failure.
  2. ``await adapter.subscribe(symbols)``  — begin receiving data.
  3. Adapter calls ``self._publish_tick()`` / ``self._publish_quote()``
     inside its internal handlers.  These methods publish to the ``EventBus``
     AND route to the ``BarAggregatorRegistry`` synchronously.
  4. ``await adapter.unsubscribe(symbols)`` — optional mid-session change.
  5. ``await adapter.disconnect()``        — clean shutdown.

WARNING — canonical routing:
  ``_publish_tick()`` and ``_publish_quote()`` are the **sole** path into the
  ``BarAggregatorRegistry``.  Do not subscribe the registry to ``Topic.RAW_TICK``
  or ``Topic.RAW_QUOTE`` on the ``EventBus`` as a second path — this would
  cause each tick to be processed twice by the aggregator.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, AsyncIterator

import structlog

from intraday_bot.core.clock import TradingClock
from intraday_bot.core.event_bus import EventBus
from intraday_bot.core.events import QuoteEvent, TickEvent, Topic
from intraday_bot.core.exceptions import DataFeedError
from intraday_bot.data.bar_aggregator import BarAggregatorRegistry
from intraday_bot.data.normalizer import DataNormalizer

logger: structlog.BoundLogger = structlog.get_logger(__name__)


class BaseMarketAdapter(ABC):
    """
    Abstract market data adapter.

    Concrete subclasses must implement ``connect``, ``subscribe``,
    ``unsubscribe``, and ``disconnect``.

    Args:
        event_bus:           Bus for publishing ``TickEvent`` / ``QuoteEvent``.
        aggregator_registry: Registry that routes events to ``BarAggregator``
            instances.  Populated via ``_publish_tick()`` / ``_publish_quote()``.
        clock:               Trading clock injected for timestamp normalisation.
        config:              Adapter-specific config dict (sub-section of
            ``config/base.yaml`` under ``data.market``).
        normalizer:          ``DataNormalizer`` instance.  A shared default
            instance is created if ``None`` is passed.
    """

    def __init__(
        self,
        event_bus: EventBus,
        aggregator_registry: BarAggregatorRegistry,
        clock: TradingClock,
        config: dict[str, Any],
        normalizer: DataNormalizer | None = None,
    ) -> None:
        self._bus: EventBus = event_bus
        self._registry: BarAggregatorRegistry = aggregator_registry
        self._clock: TradingClock = clock
        self._config: dict[str, Any] = config
        self._normalizer: DataNormalizer = normalizer or DataNormalizer()
        self._subscribed_symbols: set[str] = set()
        self._connected: bool = False

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abstractmethod
    async def connect(self) -> None:
        """
        Establish a connection to the data provider.

        Implementations must:
          - Set ``self._connected = True`` on success.
          - Raise ``DataFeedError`` if the connection cannot be established
            after all retry attempts are exhausted.
          - Use exponential backoff between retries.

        Raises:
            DataFeedError: If the connection fails after all retries.
        """

    @abstractmethod
    async def subscribe(self, symbols: list[str]) -> None:
        """
        Subscribe to market data for *symbols*.

        Implementations must:
          - Call ``DataNormalizer.normalize_symbol()`` on each symbol.
          - Call ``self._registry.ensure_symbol(normalised)`` to prepare
            bar aggregators before data starts flowing.
          - Add normalised symbols to ``self._subscribed_symbols``.

        Args:
            symbols: Raw ticker symbols (normalised internally).

        Raises:
            DataFeedError: If the subscription request fails.
        """

    @abstractmethod
    async def unsubscribe(self, symbols: list[str]) -> None:
        """
        Cancel subscriptions for *symbols*.

        Args:
            symbols: Raw ticker symbols to unsubscribe.

        Raises:
            DataFeedError: If the unsubscribe request fails.
        """

    @abstractmethod
    async def disconnect(self) -> None:
        """
        Gracefully close the connection and release all resources.

        Implementations must set ``self._connected = False``.
        Must not raise; log errors and return cleanly.
        """

    # ------------------------------------------------------------------
    # Optional async generator interface (pull model)
    # ------------------------------------------------------------------

    async def stream(self) -> AsyncIterator[TickEvent | QuoteEvent]:
        """
        Async generator yielding normalised events as they arrive.

        This system uses a **push model** (EventBus callbacks).  The pull
        model is provided as an optional override for adapters or test harnesses
        that prefer generator semantics.

        The base class implementation raises ``NotImplementedError`` immediately
        (as a plain async function, not a generator) so callers receive the
        exception on ``await`` without needing to iterate.

        Adapters that use the push/callback model (the default) must NOT call
        this method.  Callers should subscribe to ``Topic.RAW_TICK`` /
        ``Topic.RAW_QUOTE`` on the ``EventBus`` instead.

        Raises:
            NotImplementedError: Always, unless overridden by a subclass.
        """
        raise NotImplementedError(
            f"{type(self).__name__} uses a push/callback model. "
            f"Subscribe to Topic.RAW_TICK or Topic.RAW_QUOTE on the EventBus "
            f"instead of calling stream()."
        )
        # Required by the type system to make the return type AsyncIterator.
        # This line is unreachable but makes the function a valid async generator.
        yield  # type: ignore[misc]

    # ------------------------------------------------------------------
    # Internal publish helpers
    # ------------------------------------------------------------------

    def _publish_tick(self, tick: TickEvent) -> None:
        """
        Publish a ``TickEvent`` to ``Topic.RAW_TICK`` and route it to the
        ``BarAggregatorRegistry``.

        This is the **single canonical path** from the adapter into both the
        EventBus and the aggregator.  Do not call ``registry.on_tick()``
        separately — it would cause double processing.

        Args:
            tick: Normalised ``TickEvent``.
        """
        self._bus.publish(Topic.RAW_TICK, tick)
        self._registry.on_tick(tick)

    def _publish_quote(self, quote: QuoteEvent) -> None:
        """
        Publish a ``QuoteEvent`` to ``Topic.RAW_QUOTE`` and route it to the
        ``BarAggregatorRegistry``.

        Args:
            quote: Normalised ``QuoteEvent``.
        """
        self._bus.publish(Topic.RAW_QUOTE, quote)
        self._registry.on_quote(quote)

    # ------------------------------------------------------------------
    # State inspection
    # ------------------------------------------------------------------

    @property
    def is_connected(self) -> bool:
        """``True`` if the adapter currently has an active connection."""
        return self._connected

    @property
    def subscribed_symbols(self) -> frozenset[str]:
        """Immutable snapshot of currently subscribed symbols."""
        return frozenset(self._subscribed_symbols)

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}("
            f"connected={self._connected}, "
            f"symbols={sorted(self._subscribed_symbols)})"
        )