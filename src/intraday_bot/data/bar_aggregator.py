"""
BarAggregator — converts ``TickEvent`` or ``QuoteEvent`` streams into
configurable OHLCV ``BarReadyEvent`` objects.

Design:
  - One ``BarAggregator`` instance handles **one** ``(symbol, resolution)`` pair.
    The ``BarAggregatorRegistry`` manages a collection of aggregators, creating
    them on demand as symbols are subscribed.
  - Partial bars are held in a ``_PartialBar`` accumulator and only emitted
    when the bar interval is complete (by time boundary or by ``flush()``).
  - Gap detection: if the timestamp of a new tick falls more than
    ``gap_threshold_factor × resolution_seconds`` after the last bar close,
    a gap is declared and handled per the configured policy.
  - Gap fill policies:
      ``"forward_fill"`` — emit synthetic bars with O/H/L/C = last close,
          zero volume. Capped at ``max_gap_fill_bars``.
      ``"zero_volume"``  — identical to ``"forward_fill"`` (zero volume, last close).
          Provided as a distinct label for downstream consumers that need to
          distinguish intentional gap-fills from real bars.
      ``"drop"``         — do not fill; skip to the current bar interval.
  - ``submit_bar()`` accepts a pre-built ``Bar`` for backtest replay.
  - ``BarAggregatorRegistry.on_tick()`` and ``on_quote()`` use a fast
    ``_known_symbols`` set to avoid dict iteration on every tick.
  - Thread safety: not thread-safe. All calls must occur on the same event loop.

Emits:
  - ``BarReadyEvent`` on ``Topic.RAW_BAR`` via the injected ``EventBus``.

Resolution durations are imported from ``src.core.events.RESOLUTION_SECONDS``
(the canonical single source of truth).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Optional

import structlog

from intraday_bot.core.clock import TradingClock
from intraday_bot.core.event_bus import EventBus
from intraday_bot.core.events import (
    RESOLUTION_SECONDS,
    BarReadyEvent,
    QuoteEvent,
    Resolution,
    TickEvent,
    Topic,
)
from intraday_bot.data.models import Bar

logger: structlog.BoundLogger = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Gap fill policies
# ---------------------------------------------------------------------------

GapFillPolicy = str  # "forward_fill" | "zero_volume" | "drop"
_VALID_GAP_POLICIES: frozenset[str] = frozenset(
    {"forward_fill", "zero_volume", "drop"}
)

_DEFAULT_GAP_THRESHOLD_FACTOR: float = 1.5
_DEFAULT_MAX_GAP_FILL_BARS: int = 10


# ---------------------------------------------------------------------------
# Internal accumulator
# ---------------------------------------------------------------------------


@dataclass
class _PartialBar:
    """
    Mutable accumulator for an in-progress OHLCV bar.

    Closed at ``bar_close`` (exclusive).  ``open``, ``high``, ``low``, and
    ``close`` are initialised to ``Decimal("0")`` as sentinel values and are
    only meaningful after ``_initialized`` is ``True``.
    """

    symbol: str
    resolution: Resolution
    bar_open: datetime
    bar_close: datetime

    open: Decimal = field(default_factory=lambda: Decimal("0"))
    high: Decimal = field(default_factory=lambda: Decimal("0"))
    low: Decimal = field(default_factory=lambda: Decimal("0"))
    close: Decimal = field(default_factory=lambda: Decimal("0"))
    volume: Decimal = field(default_factory=lambda: Decimal("0"))

    _vwap_numerator: Decimal = field(
        default_factory=lambda: Decimal("0"), repr=False
    )
    _vwap_denominator: Decimal = field(
        default_factory=lambda: Decimal("0"), repr=False
    )

    trade_count: int = 0
    _initialized: bool = field(default=False, repr=False)

    def on_tick(self, price: Decimal, size: Decimal) -> None:
        """Update the accumulator with a new trade tick."""
        if not self._initialized:
            self.open = price
            self.high = price
            self.low = price
            self.close = price
            self._initialized = True
        else:
            if price > self.high:
                self.high = price
            if price < self.low:
                self.low = price
            self.close = price
        self.volume += size
        self._vwap_numerator += price * size
        self._vwap_denominator += size
        self.trade_count += 1

    @property
    def vwap(self) -> Optional[Decimal]:
        """Volume-weighted average price; ``None`` if no volume."""
        if self._vwap_denominator == Decimal("0"):
            return None
        return self._vwap_numerator / self._vwap_denominator

    def is_empty(self) -> bool:
        """``True`` if no ticks have been processed."""
        return not self._initialized

    def to_bar(self) -> Bar:
        """
        Materialise the accumulator into a frozen ``Bar`` domain model.

        Raises:
            ValueError: If called on an uninitialised (empty) accumulator.
        """
        if self.is_empty():
            raise ValueError(
                f"Cannot materialise an empty PartialBar for "
                f"{self.symbol} @ {self.bar_open.isoformat()}"
            )
        return Bar(
            symbol=self.symbol,
            resolution=self.resolution,
            bar_open=self.bar_open,
            bar_close=self.bar_close,
            open=self.open,
            high=self.high,
            low=self.low,
            close=self.close,
            volume=self.volume,
            vwap=self.vwap,
            trade_count=self.trade_count,
        )


# ---------------------------------------------------------------------------
# Single-symbol bar aggregator
# ---------------------------------------------------------------------------


class BarAggregator:
    """
    Aggregates a stream of ``TickEvent`` / ``QuoteEvent`` objects into
    time-bucketed OHLCV ``BarReadyEvent`` objects for a single
    ``(symbol, resolution)`` pair.

    Args:
        symbol:               Normalised ticker to aggregate.
        resolution:           Target bar resolution.
        event_bus:            Bus to publish completed ``BarReadyEvent`` objects on.
        clock:                Trading clock; used to timestamp synthetic gap bars.
        gap_fill_policy:      One of ``"forward_fill"``, ``"zero_volume"``, ``"drop"``.
        gap_threshold_factor: Multiplier of ``resolution_seconds`` used to detect
            gaps.  Default ``1.5``.
        max_gap_fill_bars:    Maximum synthetic bars emitted per gap event.
            Default ``10``.

    Raises:
        ValueError: If *resolution* is ``Resolution.TICK`` or an unknown
            *gap_fill_policy* is supplied.
    """

    def __init__(
        self,
        symbol: str,
        resolution: Resolution,
        event_bus: EventBus,
        clock: TradingClock,
        gap_fill_policy: GapFillPolicy = "forward_fill",
        gap_threshold_factor: float = _DEFAULT_GAP_THRESHOLD_FACTOR,
        max_gap_fill_bars: int = _DEFAULT_MAX_GAP_FILL_BARS,
    ) -> None:
        if resolution == Resolution.TICK:
            raise ValueError(
                "BarAggregator does not support Resolution.TICK — "
                "TICK resolution bars are already individual ticks."
            )
        if gap_fill_policy not in _VALID_GAP_POLICIES:
            raise ValueError(
                f"Unknown gap_fill_policy {gap_fill_policy!r}. "
                f"Must be one of: {sorted(_VALID_GAP_POLICIES)}"
            )
        res_secs = RESOLUTION_SECONDS.get(resolution)
        if res_secs is None:
            raise ValueError(
                f"Resolution {resolution!r} has no known duration in "
                f"RESOLUTION_SECONDS.  Cannot construct BarAggregator."
            )

        self.symbol: str = symbol
        self.resolution: Resolution = resolution
        self._bus: EventBus = event_bus
        self._clock: TradingClock = clock
        self._gap_fill_policy: GapFillPolicy = gap_fill_policy
        self._gap_threshold_factor: float = gap_threshold_factor
        self._max_gap_fill_bars: int = max_gap_fill_bars
        self._resolution_seconds: int = res_secs
        self._bar_duration: timedelta = timedelta(seconds=res_secs)

        self._partial: Optional[_PartialBar] = None
        self._last_completed_bar: Optional[Bar] = None

        logger.info(
            "bar_aggregator_created",
            symbol=symbol,
            resolution=resolution.value,
            gap_fill_policy=gap_fill_policy,
        )

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def on_tick(self, event: TickEvent) -> None:
        """
        Process a ``TickEvent``.

        Closes the current partial bar if the tick falls outside its interval,
        emits the closed bar, handles any gap, then opens a new accumulator.

        Args:
            event: Incoming ``TickEvent``; symbol must match ``self.symbol``.
        """
        if event.symbol != self.symbol:
            return
        self._process_price_point(
            timestamp=event.timestamp,
            price=event.price,
            size=event.size,
        )

    def on_quote(self, event: QuoteEvent) -> None:
        """
        Process a ``QuoteEvent`` as a mid-price synthetic tick with zero size.

        Quotes are used for instruments where trade-level tick data is
        unavailable.  Volume accumulation is not possible so all bars produced
        this way have ``volume=0``.

        Args:
            event: Incoming ``QuoteEvent``; symbol must match ``self.symbol``.
        """
        if event.symbol != self.symbol:
            return
        mid = (event.bid + event.ask) / Decimal("2")
        self._process_price_point(
            timestamp=event.timestamp,
            price=mid,
            size=Decimal("0"),
        )

    def submit_bar(self, bar: Bar) -> None:
        """
        Inject a pre-built ``Bar`` directly — used by the backtest replay path.

        The bar is emitted immediately on ``Topic.RAW_BAR`` and recorded as
        ``_last_completed_bar`` so gap detection continues to work correctly.

        Args:
            bar: Completed ``Bar`` domain model.  Symbol and resolution must match.
        """
        if bar.symbol != self.symbol or bar.resolution != self.resolution:
            return
        self._emit_bar(bar)

    def flush(self) -> None:
        """
        Force-close and emit any in-progress partial bar.

        Called by ``SessionGuard`` at end-of-session to ensure the last
        partial bar of the day is published before the engine shuts down.
        No-op if the current accumulator is empty.
        """
        if self._partial is not None and not self._partial.is_empty():
            bar = self._partial.to_bar()
            logger.debug(
                "bar_aggregator_flush",
                symbol=self.symbol,
                resolution=self.resolution.value,
                bar_open=bar.bar_open.isoformat(),
            )
            self._emit_bar(bar)
        self._partial = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _process_price_point(
        self,
        timestamp: datetime,
        price: Decimal,
        size: Decimal,
    ) -> None:
        """Core tick/quote routing logic."""
        bar_open = self._bucket_start(timestamp)
        bar_close = bar_open + self._bar_duration

        # First tick ever — open a new partial bar.
        if self._partial is None:
            self._partial = _PartialBar(
                symbol=self.symbol,
                resolution=self.resolution,
                bar_open=bar_open,
                bar_close=bar_close,
            )
            self._partial.on_tick(price, size)
            return

        # Tick belongs to the current bar interval — just accumulate.
        if bar_open == self._partial.bar_open:
            self._partial.on_tick(price, size)
            return

        # Tick is ahead of the current bar — close current, handle gap, open new.
        if bar_open > self._partial.bar_open:
            if not self._partial.is_empty():
                completed = self._partial.to_bar()
                self._emit_bar(completed)
                self._handle_gap(
                    after_bar=completed,
                    next_bar_open=bar_open,
                )
            # Open new accumulator.
            self._partial = _PartialBar(
                symbol=self.symbol,
                resolution=self.resolution,
                bar_open=bar_open,
                bar_close=bar_close,
            )
            self._partial.on_tick(price, size)
            return

        # Tick is *behind* the current bar (out-of-order / replay artefact).
        logger.warning(
            "bar_aggregator_late_tick_dropped",
            symbol=self.symbol,
            resolution=self.resolution.value,
            tick_timestamp=timestamp.isoformat(),
            current_bar_open=self._partial.bar_open.isoformat(),
        )

    def _bucket_start(self, timestamp: datetime) -> datetime:
        """
        Compute the bar-open boundary for *timestamp* by flooring to the
        nearest multiple of ``_resolution_seconds`` since the UTC epoch.

        All bar boundaries are epoch-aligned so they are globally consistent
        across symbols and aggregator instances.

        Args:
            timestamp: UTC-aware tick/quote timestamp.

        Returns:
            UTC-aware bar-open datetime at the resolution boundary.
        """
        epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
        elapsed = (timestamp - epoch).total_seconds()
        floored = (
            math.floor(elapsed / self._resolution_seconds)
            * self._resolution_seconds
        )
        return epoch + timedelta(seconds=floored)

    def _emit_bar(self, bar: Bar) -> None:
        """Wrap *bar* in a ``BarReadyEvent`` and publish it to the bus."""
        event = BarReadyEvent(
            symbol=bar.symbol,
            resolution=bar.resolution,
            bar_open=bar.bar_open,
            bar_close=bar.bar_close,
            open=bar.open,
            high=bar.high,
            low=bar.low,
            close=bar.close,
            volume=bar.volume,
            vwap=bar.vwap,
            trade_count=bar.trade_count,
        )
        self._bus.publish(Topic.RAW_BAR, event)
        self._last_completed_bar = bar
        logger.debug(
            "bar_aggregator_bar_emitted",
            symbol=bar.symbol,
            resolution=bar.resolution.value,
            bar_open=bar.bar_open.isoformat(),
            close=str(bar.close),
            volume=str(bar.volume),
        )

    def _handle_gap(self, after_bar: Bar, next_bar_open: datetime) -> None:
        """
        Detect and handle a gap between *after_bar.bar_close* and *next_bar_open*.

        A gap is declared when the interval between ``after_bar.bar_close`` and
        ``next_bar_open`` exceeds ``gap_threshold_factor × resolution_seconds``.

        Negative or zero ``gap_seconds`` (consecutive or out-of-order bars)
        are silently ignored — no fill is emitted.
        """
        gap_seconds = (next_bar_open - after_bar.bar_close).total_seconds()

        # Guard: negative gap (replay artefact) or perfectly consecutive bar.
        if gap_seconds <= 0:
            return

        if gap_seconds <= self._gap_threshold_factor * self._resolution_seconds:
            return  # Normal consecutive bar — no gap.

        missing_bars = int(gap_seconds / self._resolution_seconds)
        logger.warning(
            "bar_aggregator_gap_detected",
            symbol=self.symbol,
            resolution=self.resolution.value,
            after_close=after_bar.bar_close.isoformat(),
            next_open=next_bar_open.isoformat(),
            missing_bars=missing_bars,
            policy=self._gap_fill_policy,
        )

        if self._gap_fill_policy == "drop":
            return

        fill_count = min(missing_bars, self._max_gap_fill_bars)
        fill_open = after_bar.bar_close

        for _ in range(fill_count):
            fill_close = fill_open + self._bar_duration
            if fill_open >= next_bar_open:
                break
            # Both "forward_fill" and "zero_volume" emit OHLC = last close,
            # volume = 0.  The distinction is surfaced via bar.resolution and
            # the gap WARNING log — downstream consumers can identify synthetic
            # bars by their zero volume and trade_count=0.
            synthetic = Bar(
                symbol=after_bar.symbol,
                resolution=after_bar.resolution,
                bar_open=fill_open,
                bar_close=fill_close,
                open=after_bar.close,
                high=after_bar.close,
                low=after_bar.close,
                close=after_bar.close,
                volume=Decimal("0"),
                vwap=after_bar.close if self._gap_fill_policy == "forward_fill" else None,
                trade_count=0,
            )
            self._emit_bar(synthetic)
            fill_open = fill_close


# ---------------------------------------------------------------------------
# Multi-symbol registry
# ---------------------------------------------------------------------------


class BarAggregatorRegistry:
    """
    Manages a collection of ``BarAggregator`` instances, one per
    ``(symbol, resolution)`` pair.

    Maintains a ``_known_symbols`` set for O(1) hot-path gating so that
    ``ensure_symbol()`` is not called on every tick in the data stream.

    Args:
        event_bus:            Shared ``EventBus`` instance.
        clock:                Shared ``TradingClock`` instance.
        resolutions:          List of ``Resolution`` values to aggregate.
        gap_fill_policy:      Forwarded to each ``BarAggregator``.
        gap_threshold_factor: Forwarded to each ``BarAggregator``.
        max_gap_fill_bars:    Forwarded to each ``BarAggregator``.
    """

    def __init__(
        self,
        event_bus: EventBus,
        clock: TradingClock,
        resolutions: list[Resolution],
        gap_fill_policy: GapFillPolicy = "forward_fill",
        gap_threshold_factor: float = _DEFAULT_GAP_THRESHOLD_FACTOR,
        max_gap_fill_bars: int = _DEFAULT_MAX_GAP_FILL_BARS,
    ) -> None:
        self._event_bus = event_bus
        self._clock = clock
        self._resolutions = resolutions
        self._gap_fill_policy = gap_fill_policy
        self._gap_threshold_factor = gap_threshold_factor
        self._max_gap_fill_bars = max_gap_fill_bars
        self._aggregators: dict[tuple[str, Resolution], BarAggregator] = {}
        # Fast O(1) membership test — avoids iterating _aggregators on every tick.
        self._known_symbols: set[str] = set()

    def ensure_symbol(self, symbol: str) -> None:
        """
        Create ``BarAggregator`` instances for *symbol* at all configured
        resolutions if they do not already exist.

        This method is idempotent and safe to call multiple times.  After the
        first call for a symbol, ``_known_symbols`` contains the symbol and
        subsequent ``on_tick`` / ``on_quote`` calls skip this method entirely.

        Args:
            symbol: Normalised ticker symbol.
        """
        if symbol in self._known_symbols:
            return
        for res in self._resolutions:
            key = (symbol, res)
            if key not in self._aggregators:
                self._aggregators[key] = BarAggregator(
                    symbol=symbol,
                    resolution=res,
                    event_bus=self._event_bus,
                    clock=self._clock,
                    gap_fill_policy=self._gap_fill_policy,
                    gap_threshold_factor=self._gap_threshold_factor,
                    max_gap_fill_bars=self._max_gap_fill_bars,
                )
        self._known_symbols.add(symbol)

    def on_tick(self, event: TickEvent) -> None:
        """
        Route *event* to all aggregators for ``event.symbol``.

        Uses ``_known_symbols`` for O(1) hot-path check.  ``ensure_symbol``
        is called only when the symbol is new; should not occur on the hot
        path after the initial subscription phase.
        """
        if event.symbol not in self._known_symbols:
            self.ensure_symbol(event.symbol)
        for res in self._resolutions:
            agg = self._aggregators.get((event.symbol, res))
            if agg is not None:
                agg.on_tick(event)

    def on_quote(self, event: QuoteEvent) -> None:
        """
        Route *event* to all aggregators for ``event.symbol``.

        Uses ``_known_symbols`` for O(1) hot-path check.
        """
        if event.symbol not in self._known_symbols:
            self.ensure_symbol(event.symbol)
        for res in self._resolutions:
            agg = self._aggregators.get((event.symbol, res))
            if agg is not None:
                agg.on_quote(event)

    def submit_bar(self, bar: Bar) -> None:
        """
        Inject a pre-built bar for a specific resolution into its aggregator.

        Creates the aggregator if it does not exist.  Used by
        ``HistoricalDataLoader`` during backtest replay.
        """
        self.ensure_symbol(bar.symbol)
        agg = self._aggregators.get((bar.symbol, bar.resolution))
        if agg is not None:
            agg.submit_bar(bar)

    def flush_all(self) -> None:
        """Flush all partial bars across all aggregators."""
        for agg in self._aggregators.values():
            agg.flush()

    def flush_symbol(self, symbol: str) -> None:
        """Flush all partial bars for *symbol* across all resolutions."""
        for res in self._resolutions:
            agg = self._aggregators.get((symbol, res))
            if agg is not None:
                agg.flush()

    def remove_symbol(self, symbol: str) -> None:
        """
        Flush and remove all aggregators for *symbol*.

        Called by ``unsubscribe()`` to release memory for symbols no longer
        actively traded.
        """
        self.flush_symbol(symbol)
        for res in self._resolutions:
            self._aggregators.pop((symbol, res), None)
        self._known_symbols.discard(symbol)
        logger.debug("bar_aggregator_registry_symbol_removed", symbol=symbol)

    def symbols(self) -> list[str]:
        """Return the list of symbols currently tracked by the registry."""
        return list(self._known_symbols)

    def aggregator_count(self) -> int:
        """Return the total number of active aggregator instances."""
        return len(self._aggregators)