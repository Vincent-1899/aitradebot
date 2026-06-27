"""
StrategyRouter — routes SignalEvents, bar events, and regime changes to
eligible strategies.

Responsibilities:
  - Subscribes to ``Topic.SIGNAL``, ``Topic.REGIME_UPDATE``, and
    ``Topic.FEATURE_READY`` on the EventBus.
  - On each ``SignalEvent``: routes to eligible strategies by (symbol,
    resolution, regime eligibility) and calls ``on_signal``.
  - On each ``RegimeUpdateEvent``: calls ``on_regime_change`` on strategies
    subscribed to the matching (symbol, resolution) pair.
  - On each ``FeatureReadyEvent``: calls ``on_bar`` on strategies subscribed
    to the matching (symbol, resolution) pair, enabling bar-level exit logic
    (e.g. MeanReversionStrategy VWAP exit).
  - Collects all non-None ``OrderRequest`` results and forwards them to the
    ``SignalAggregator``.
  - Enforces at most one ENTER intent per symbol per bar across all strategies
    when ``allow_multi_strategy_per_symbol=False`` (default).

Symbol conflict policy:
  When ``allow_multi_strategy_per_symbol=False``, only the first eligible
  strategy (by registration order) may produce an ENTER for a given symbol
  per event dispatch.  EXIT, SCALE, and REDUCE intents from any strategy are
  always forwarded unconditionally.
"""

from __future__ import annotations

import threading
from typing import Optional

import structlog

from intraday_bot.core.event_bus import EventBus
from intraday_bot.core.events import (
    FeatureReadyEvent,
    RegimeLabel,
    RegimeUpdateEvent,
    Resolution,
    Topic,
)
from intraday_bot.signals.base_model import SignalEvent
from intraday_bot.strategies.base_strategy import (
    BaseStrategy,
    OrderRequest,
    TradeIntent,
)
from intraday_bot.strategies.signal_aggregator import SignalAggregator

logger: structlog.BoundLogger = structlog.get_logger(__name__)


class StrategyRouter:
    """
    Central router and lifecycle manager for registered strategies.

    Args:
        event_bus:                       Shared ``EventBus``.
        signal_aggregator:               ``SignalAggregator`` that receives
                                         approved ``OrderRequest`` objects.
        allow_multi_strategy_per_symbol: If ``False`` (default), only one
                                         strategy may ENTER per symbol per
                                         event dispatch.
    """

    def __init__(
        self,
        event_bus: EventBus,
        signal_aggregator: SignalAggregator,
        allow_multi_strategy_per_symbol: bool = False,
    ) -> None:
        self._bus = event_bus
        self._aggregator = signal_aggregator
        self._allow_multi = allow_multi_strategy_per_symbol
        self._strategies: list[BaseStrategy] = []
        self._lock = threading.Lock()
        self._session_active: bool = False
        logger.info(
            "strategy_router_created",
            allow_multi=allow_multi_strategy_per_symbol,
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def register(self) -> None:
        """
        Subscribe to ``Topic.SIGNAL``, ``Topic.REGIME_UPDATE``, and
        ``Topic.FEATURE_READY``.
        """
        self._bus.subscribe(Topic.SIGNAL, self._handle_signal)
        self._bus.subscribe(Topic.REGIME_UPDATE, self._handle_regime_update)
        self._bus.subscribe(Topic.FEATURE_READY, self._handle_feature_ready)
        logger.info("strategy_router_registered")

    def unregister(self) -> None:
        """Unsubscribe all EventBus handlers."""
        self._bus.unsubscribe(Topic.SIGNAL, self._handle_signal)
        self._bus.unsubscribe(Topic.REGIME_UPDATE, self._handle_regime_update)
        self._bus.unsubscribe(Topic.FEATURE_READY, self._handle_feature_ready)
        logger.info("strategy_router_unregistered")

    def set_session_active(self, active: bool) -> None:
        """
        Enable or disable all strategy evaluation.

        Called by ``SessionGuard`` (Phase 8) at market open and close.
        When ``False``, all incoming events are ignored and all strategies
        are disabled.
        """
        with self._lock:
            self._session_active = active
            for strategy in self._strategies:
                strategy.enable() if active else strategy.disable()
        logger.info("strategy_router_session_active", active=active)

    # ------------------------------------------------------------------
    # Strategy registration
    # ------------------------------------------------------------------

    def add_strategy(self, strategy: BaseStrategy) -> None:
        """
        Register a strategy.

        Strategies are evaluated in registration order.  Register higher-
        priority strategies first.
        """
        with self._lock:
            self._strategies.append(strategy)
        logger.info(
            "strategy_added",
            strategy_id=strategy.strategy_id,
            symbols=sorted(strategy.symbols),
            resolutions=[r.value for r in sorted(strategy.resolutions)],
        )

    def remove_strategy(self, strategy_id: str) -> bool:
        """Remove a strategy by ID. Returns ``True`` if found and removed."""
        with self._lock:
            before = len(self._strategies)
            self._strategies = [
                s for s in self._strategies if s.strategy_id != strategy_id
            ]
            removed = len(self._strategies) < before
        if removed:
            logger.info("strategy_removed", strategy_id=strategy_id)
        return removed

    # ------------------------------------------------------------------
    # EventBus handlers
    # ------------------------------------------------------------------

    def _handle_signal(self, event: SignalEvent) -> None:
        """
        Route a ``SignalEvent`` to all eligible strategies.

        ``SignalDirection.FLAT`` is forwarded normally.
        """
        with self._lock:
            if not self._session_active:
                return
            strategies = list(self._strategies)

        self._dispatch_signal(event, strategies, submit=True)

    def _handle_regime_update(self, event: RegimeUpdateEvent) -> None:
        """
        Route a regime change to strategies matching (symbol, resolution).

        Guards both symbol AND resolution so a M1 regime event does not
        trigger strategies subscribed only to M5.
        """
        with self._lock:
            if not self._session_active:
                return
            strategies = list(self._strategies)

        for strategy in strategies:
            # Guard both symbol AND resolution (fix RT2)
            if event.symbol not in strategy.symbols:
                continue
            if event.resolution not in strategy.resolutions:
                continue

            try:
                request = strategy.on_regime_change(
                    event.symbol,
                    event.resolution,
                    event.regime,
                    event.prev_regime,
                )
            except Exception:
                logger.exception(
                    "strategy_on_regime_change_error",
                    strategy_id=strategy.strategy_id,
                    symbol=event.symbol,
                )
                continue

            if request is not None:
                self._aggregator.submit(request)

    def _handle_feature_ready(self, event: FeatureReadyEvent) -> None:
        """
        Call ``on_bar`` on all strategies subscribed to (symbol, resolution).

        This is the hook that makes bar-driven exit logic (VWAP reversion,
        RSI normalisation) fire on every bar, independently of whether a
        ``SignalEvent`` is published on that bar.
        """
        with self._lock:
            if not self._session_active:
                return
            strategies = list(self._strategies)

        for strategy in strategies:
            if event.symbol not in strategy.symbols:
                continue
            if event.resolution not in strategy.resolutions:
                continue

            try:
                request = strategy.on_bar(
                    event.symbol,
                    event.resolution,
                    event.bar_close,
                )
            except Exception:
                logger.exception(
                    "strategy_on_bar_error",
                    strategy_id=strategy.strategy_id,
                    symbol=event.symbol,
                )
                continue

            if request is not None:
                self._aggregator.submit(request)

    # ------------------------------------------------------------------
    # Backtesting interface (called directly, bypassing EventBus)
    # ------------------------------------------------------------------

    def route_signal(self, event: SignalEvent) -> list[OrderRequest]:
        """
        Route a signal directly in backtest replay.

        Does NOT submit to the aggregator — the backtest loop calls
        ``aggregator.drain()`` after each bar.  Returns the list of
        accepted ``OrderRequest`` objects so the caller can inspect them
        without consuming from the queue.

        Note: call ``aggregator.submit(req)`` externally if you want the
        backtest risk gate to pick them up via ``drain()``.  Alternatively,
        use the returned list directly with a paper risk gate.
        """
        with self._lock:
            strategies = list(self._strategies)

        return self._dispatch_signal(event, strategies, submit=False)

    def route_regime_change(self, event: RegimeUpdateEvent) -> list[OrderRequest]:
        """
        Route a regime change directly in backtest replay.

        Returns EXIT ``OrderRequest`` objects without submitting to the
        aggregator.
        """
        requests: list[OrderRequest] = []

        with self._lock:
            strategies = list(self._strategies)

        for strategy in strategies:
            if event.symbol not in strategy.symbols:
                continue
            if event.resolution not in strategy.resolutions:
                continue
            try:
                request = strategy.on_regime_change(
                    event.symbol,
                    event.resolution,
                    event.regime,
                    event.prev_regime,
                )
            except Exception:
                logger.exception(
                    "strategy_route_regime_change_error",
                    strategy_id=strategy.strategy_id,
                )
                continue
            if request is not None:
                requests.append(request)

        return requests

    def route_bar(self, event: FeatureReadyEvent) -> list[OrderRequest]:
        """
        Route a bar event directly in backtest replay.

        Calls ``on_bar`` on strategies subscribed to (symbol, resolution).
        Returns EXIT requests without submitting to the aggregator.
        """
        requests: list[OrderRequest] = []

        with self._lock:
            strategies = list(self._strategies)

        for strategy in strategies:
            if event.symbol not in strategy.symbols:
                continue
            if event.resolution not in strategy.resolutions:
                continue
            try:
                request = strategy.on_bar(
                    event.symbol,
                    event.resolution,
                    event.bar_close,
                )
            except Exception:
                logger.exception(
                    "strategy_route_bar_error",
                    strategy_id=strategy.strategy_id,
                )
                continue
            if request is not None:
                requests.append(request)

        return requests

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    def list_strategies(self) -> list[dict]:
        """Return a summary of registered strategies for the dashboard."""
        with self._lock:
            return [
                {
                    "strategy_id": s.strategy_id,
                    "enabled": s.enabled,
                    "symbols": sorted(s.symbols),
                    "resolutions": [r.value for r in sorted(s.resolutions)],
                }
                for s in self._strategies
            ]

    # ------------------------------------------------------------------
    # Internal shared dispatch
    # ------------------------------------------------------------------

    def _dispatch_signal(
        self,
        event: SignalEvent,
        strategies: list[BaseStrategy],
        submit: bool,
    ) -> list[OrderRequest]:
        """
        Core dispatch logic shared by live and backtest paths.

        Args:
            event:      The ``SignalEvent`` to dispatch.
            strategies: Snapshot of registered strategies.
            submit:     If ``True``, accepted requests are also submitted to
                        the aggregator (live path).
                        If ``False``, only returned (backtest path).

        Returns:
            List of accepted ``OrderRequest`` objects.
        """
        entered_symbols: set[str] = set()
        requests: list[OrderRequest] = []

        for strategy in strategies:
            if event.symbol not in strategy.symbols:
                continue
            if event.resolution not in strategy.resolutions:
                continue

            try:
                request = strategy.on_signal(
                    event.symbol, event.resolution, event
                )
            except Exception:
                logger.exception(
                    "strategy_on_signal_error",
                    strategy_id=strategy.strategy_id,
                    symbol=event.symbol,
                )
                continue

            if request is None:
                continue

            # Enforce single-ENTER-per-symbol policy
            if (
                not self._allow_multi
                and request.intent == TradeIntent.ENTER
                and request.symbol in entered_symbols
            ):
                logger.debug(
                    "strategy_router_blocked_duplicate_enter",
                    symbol=request.symbol,
                    strategy_id=strategy.strategy_id,
                )
                continue

            if request.intent == TradeIntent.ENTER:
                entered_symbols.add(request.symbol)

            requests.append(request)
            if submit:
                self._aggregator.submit(request)

        return requests