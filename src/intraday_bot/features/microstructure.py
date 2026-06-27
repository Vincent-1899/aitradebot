"""
MicrostructureFeatureEngine — tick and quote-derived microstructure features.

Subscribes to ``Topic.RAW_TICK`` and ``Topic.RAW_QUOTE`` on the ``EventBus``
and computes per-symbol microstructure features on a rolling intrabar basis.

Features computed (per completed bar):
  Spread:
    - ``spread_abs``           — ask - bid  (absolute)
    - ``spread_rel``           — (ask - bid) / mid_price  (relative)

  Quote imbalance:
    - ``quote_imbalance``      — (bid_size - ask_size) / (bid_size + ask_size)
                                 ∈ [-1, 1]

  Trade flow:
    - ``buy_volume``           — volume classified as buyer-initiated
    - ``sell_volume``          — volume classified as seller-initiated
    - ``order_flow_imbalance`` — (buy_vol - sell_vol) / (buy_vol + sell_vol)
                                 ∈ [-1, 1]

  Rolling trade pressure (crosses bar boundaries):
    - ``trade_pressure``       — EMA of order_flow_imbalance

  Intrabar microstructure volatility:
    - ``tick_vol``             — std of intrabar log(price_t / price_{t-1})

  Activity rates:
    - ``quote_rate``           — quote updates per bar
    - ``trade_rate``           — trade ticks per bar

Graceful degradation:
  - No quote data → ``spread_abs``, ``spread_rel``, ``quote_imbalance`` are ``NaN``.
  - No explicit trade side → tick rule (price direction) used as proxy.

Bar boundary detection uses the same epoch-floor bucketing as ``BarAggregator``
so boundaries are aligned with the technical feature engine.

The microstructure engine exposes a pull interface via ``get_snapshot()`` rather
than pushing directly to ``FeatureStore``.  The Phase 4 ``FeatureEnginePipeline``
merges microstructure snapshots with technical rows before the combined vector
is pushed to the store.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Optional

import numpy as np
import structlog

from intraday_bot.core.event_bus import EventBus
from intraday_bot.core.events import (
    RESOLUTION_SECONDS,
    QuoteEvent,
    Resolution,
    Side,
    TickEvent,
    Topic,
)

logger: structlog.BoundLogger = structlog.get_logger(__name__)

_TRADE_PRESSURE_ALPHA: float = 0.1
_MAX_TICK_VOL_WINDOW: int = 500

# Module-level constant — avoids per-tick allocation of the epoch datetime.
_UTC_EPOCH: datetime = datetime(1970, 1, 1, tzinfo=timezone.utc)


# ---------------------------------------------------------------------------
# Per-bar microstructure accumulator
# ---------------------------------------------------------------------------


@dataclass
class _BarMicroAccumulator:
    """
    Resets at each bar boundary.  Accumulates tick and quote events within
    a single bar interval for one symbol.
    """

    bar_open: datetime

    # Quote state (latest quote seen in this bar)
    last_bid: Optional[float] = None
    last_ask: Optional[float] = None
    last_bid_size: Optional[float] = None
    last_ask_size: Optional[float] = None
    quote_count: int = 0

    # Trade state
    last_trade_price: Optional[float] = None
    buy_volume: float = 0.0
    sell_volume: float = 0.0
    trade_count: int = 0

    # Intrabar tick log-returns — bounded deque for O(1) append/evict
    _tick_log_returns: deque = field(
        default_factory=lambda: deque(maxlen=_MAX_TICK_VOL_WINDOW),
        repr=False,
    )

    def on_quote(self, event: QuoteEvent) -> None:
        """Update best-bid/ask state."""
        self.last_bid = float(event.bid)
        self.last_ask = float(event.ask)
        self.last_bid_size = float(event.bid_size)
        self.last_ask_size = float(event.ask_size)
        self.quote_count += 1

    def on_tick(self, event: TickEvent) -> None:
        """
        Update trade state.

        Uses explicit side if available; falls back to tick rule (price
        direction vs. previous trade price).
        """
        price = float(event.price)
        size = float(event.size)

        if event.side == Side.LONG:
            self.buy_volume += size
        elif event.side == Side.SHORT:
            self.sell_volume += size
        else:
            # Tick rule
            if self.last_trade_price is not None:
                if price > self.last_trade_price:
                    self.buy_volume += size
                elif price < self.last_trade_price:
                    self.sell_volume += size
                # Zero-tick: unclassified (neither buy nor sell accumulated)

        # Intrabar log return
        if (
            self.last_trade_price is not None
            and self.last_trade_price > 0.0
            and price > 0.0
        ):
            try:
                self._tick_log_returns.append(math.log(price / self.last_trade_price))
            except ValueError:
                pass

        self.last_trade_price = price
        self.trade_count += 1

    def snapshot(self) -> dict[str, float]:
        """
        Materialise a microstructure feature dict from the current bar state.

        Returns:
            Dict mapping feature name → float.  NaN where data is unavailable.
        """
        # Spread features
        if self.last_bid is not None and self.last_ask is not None:
            spread_abs = self.last_ask - self.last_bid
            mid = (self.last_ask + self.last_bid) / 2.0
            spread_rel = spread_abs / mid if mid > 0.0 else float("nan")
        else:
            spread_abs = float("nan")
            spread_rel = float("nan")

        # Quote imbalance
        if self.last_bid_size is not None and self.last_ask_size is not None:
            total_sz = self.last_bid_size + self.last_ask_size
            quote_imbalance = (
                (self.last_bid_size - self.last_ask_size) / total_sz
                if total_sz > 0.0
                else 0.0
            )
        else:
            quote_imbalance = float("nan")

        # Order flow imbalance
        total_vol = self.buy_volume + self.sell_volume
        ofi = (
            (self.buy_volume - self.sell_volume) / total_vol
            if total_vol > 0.0
            else 0.0
        )

        # Intrabar tick volatility
        tick_log_list = list(self._tick_log_returns)
        tick_vol = (
            float(np.std(tick_log_list, ddof=1))
            if len(tick_log_list) >= 2
            else float("nan")
        )

        return {
            "spread_abs": spread_abs,
            "spread_rel": spread_rel,
            "quote_imbalance": quote_imbalance,
            "buy_volume": self.buy_volume,
            "sell_volume": self.sell_volume,
            "order_flow_imbalance": ofi,
            "tick_vol": tick_vol,
            "quote_rate": float(self.quote_count),
            "trade_rate": float(self.trade_count),
        }


# ---------------------------------------------------------------------------
# Per-symbol rolling state
# ---------------------------------------------------------------------------


@dataclass
class _SymbolMicroState:
    """
    Persistent rolling state for one symbol across bar boundaries.

    Holds the current intrabar accumulator, the rolling EMA trade pressure
    (which intentionally persists across bars), and the last completed bar
    snapshot.
    """

    symbol: str
    resolution: Resolution

    trade_pressure_ema: float = 0.0
    last_bar_snapshot: Optional[dict[str, float]] = field(default=None, repr=False)
    _current_bar: Optional[_BarMicroAccumulator] = field(default=None, repr=False)

    def _bar_open_for(self, ts: datetime, resolution_seconds: int) -> datetime:
        """Epoch-floor *ts* to the resolution boundary (UTC)."""
        elapsed = (ts - _UTC_EPOCH).total_seconds()
        floored = math.floor(elapsed / resolution_seconds) * resolution_seconds
        return _UTC_EPOCH + timedelta(seconds=floored)

    def _close_bar_and_open_new(
        self, new_bar_open: datetime
    ) -> Optional[dict[str, float]]:
        """
        Close the current accumulator, update trade_pressure_ema, save
        snapshot to ``last_bar_snapshot``, and open a new accumulator.

        Returns:
            The completed bar snapshot dict, or ``None`` if the current bar
            was empty (no ticks or quotes).
        """
        completed_snapshot: Optional[dict[str, float]] = None
        if self._current_bar is not None:
            snap = self._current_bar.snapshot()
            ofi = snap.get("order_flow_imbalance", 0.0)
            if not math.isnan(ofi):
                self.trade_pressure_ema = (
                    _TRADE_PRESSURE_ALPHA * ofi
                    + (1.0 - _TRADE_PRESSURE_ALPHA) * self.trade_pressure_ema
                )
            snap["trade_pressure"] = self.trade_pressure_ema
            self.last_bar_snapshot = snap
            completed_snapshot = snap

        self._current_bar = _BarMicroAccumulator(bar_open=new_bar_open)
        return completed_snapshot

    def on_tick(
        self, event: TickEvent, resolution_seconds: int
    ) -> Optional[dict[str, float]]:
        """
        Route a tick to the current bar accumulator.

        Crosses bar boundaries, closes the accumulator, and returns the
        completed snapshot when a boundary is detected.

        Returns:
            Completed bar snapshot if a bar boundary was crossed, else ``None``.
        """
        bar_open = self._bar_open_for(event.timestamp, resolution_seconds)
        completed: Optional[dict[str, float]] = None

        if self._current_bar is None:
            self._current_bar = _BarMicroAccumulator(bar_open=bar_open)
        elif bar_open > self._current_bar.bar_open:
            completed = self._close_bar_and_open_new(bar_open)

        self._current_bar.on_tick(event)
        return completed

    def on_quote(self, event: QuoteEvent, resolution_seconds: int) -> None:
        """
        Route a quote to the current bar accumulator.

        If the quote crosses a bar boundary, the old accumulator is properly
        closed and its snapshot saved (so ``get_snapshot()`` remains current),
        even though quotes do not trigger a ``FeatureReadyEvent``.
        """
        bar_open = self._bar_open_for(event.timestamp, resolution_seconds)

        if self._current_bar is None:
            self._current_bar = _BarMicroAccumulator(bar_open=bar_open)
        elif bar_open > self._current_bar.bar_open:
            # Close and save snapshot — do not return it; ticks drive events.
            self._close_bar_and_open_new(bar_open)

        self._current_bar.on_quote(event)

    def get_snapshot(self) -> dict[str, float]:
        """
        Return the most recently completed bar snapshot.

        Falls back to the current intrabar state if no bar has completed yet.
        Returns all-NaN if no data has arrived at all.
        """
        if self.last_bar_snapshot is not None:
            return self.last_bar_snapshot
        if self._current_bar is not None:
            snap = self._current_bar.snapshot()
            snap["trade_pressure"] = self.trade_pressure_ema
            return snap
        return _empty_micro_snapshot()


def _empty_micro_snapshot() -> dict[str, float]:
    """Return a snapshot where all features are NaN."""
    return {
        "spread_abs": float("nan"),
        "spread_rel": float("nan"),
        "quote_imbalance": float("nan"),
        "buy_volume": float("nan"),
        "sell_volume": float("nan"),
        "order_flow_imbalance": float("nan"),
        "tick_vol": float("nan"),
        "quote_rate": float("nan"),
        "trade_rate": float("nan"),
        "trade_pressure": float("nan"),
    }


# ---------------------------------------------------------------------------
# Feature engine
# ---------------------------------------------------------------------------


class MicrostructureFeatureEngine:
    """
    Stateful streaming microstructure feature engine.

    Subscribes to ``Topic.RAW_TICK`` and ``Topic.RAW_QUOTE`` on the
    ``EventBus`` and maintains per-symbol, per-resolution microstructure state.

    Exposes a pull interface via ``get_snapshot()`` — consumers (the Phase 4
    pipeline) call this after receiving a ``FeatureReadyEvent`` to retrieve
    the matching microstructure snapshot for merging.

    Handler convention: ``_handle_tick`` and ``_handle_quote`` are plain
    synchronous methods registered with the bus.  See
    ``TechnicalFeatureEngine.register()`` for the dispatch model note.

    Args:
        event_bus:   Shared ``EventBus``.
        resolutions: Resolutions to track.
    """

    def __init__(
        self,
        event_bus: EventBus,
        resolutions: list[Resolution],
    ) -> None:
        self._bus = event_bus
        self._resolutions: list[Resolution] = resolutions
        self._resolution_seconds: dict[Resolution, int] = {
            r: RESOLUTION_SECONDS[r]
            for r in resolutions
            if r in RESOLUTION_SECONDS
        }
        self._states: dict[tuple[str, Resolution], _SymbolMicroState] = {}
        logger.info(
            "microstructure_feature_engine_created",
            resolutions=[r.value for r in resolutions],
        )

    def register(self) -> None:
        """Subscribe to ``Topic.RAW_TICK`` and ``Topic.RAW_QUOTE``."""
        self._bus.subscribe(Topic.RAW_TICK, self._handle_tick)
        self._bus.subscribe(Topic.RAW_QUOTE, self._handle_quote)
        logger.info("microstructure_feature_engine_registered")

    def _handle_tick(self, event: TickEvent) -> None:
        """Synchronous tick handler dispatched by the bus consumer loop."""
        for res, res_secs in self._resolution_seconds.items():
            state = self._get_or_create_state(event.symbol, res)
            try:
                completed = state.on_tick(event, res_secs)
                if completed is not None:
                    logger.debug(
                        "microstructure_bar_completed",
                        symbol=event.symbol,
                        resolution=res.value,
                        ofi=round(
                            completed.get("order_flow_imbalance", float("nan")), 4
                        ),
                    )
            except Exception:
                logger.exception(
                    "microstructure_tick_error",
                    symbol=event.symbol,
                    resolution=res.value,
                )

    def _handle_quote(self, event: QuoteEvent) -> None:
        """Synchronous quote handler dispatched by the bus consumer loop."""
        for res, res_secs in self._resolution_seconds.items():
            state = self._get_or_create_state(event.symbol, res)
            try:
                state.on_quote(event, res_secs)
            except Exception:
                logger.exception(
                    "microstructure_quote_error",
                    symbol=event.symbol,
                    resolution=res.value,
                )

    # Keep public async-named methods as thin wrappers so callers that
    # previously used ``await engine.on_tick(event)`` are not broken.
    async def on_tick(self, event: TickEvent) -> None:
        """Async-compatible public shim — delegates to ``_handle_tick``."""
        self._handle_tick(event)

    async def on_quote(self, event: QuoteEvent) -> None:
        """Async-compatible public shim — delegates to ``_handle_quote``."""
        self._handle_quote(event)

    def get_snapshot(self, symbol: str, resolution: Resolution) -> dict[str, float]:
        """
        Return the latest microstructure feature snapshot for
        ``(symbol, resolution)``.

        Returns an all-NaN snapshot if no data exists for this key.
        """
        key = (symbol, resolution)
        state = self._states.get(key)
        if state is None:
            return _empty_micro_snapshot()
        return state.get_snapshot()

    def reset_symbol(self, symbol: str) -> None:
        """Remove all state for *symbol* across all resolutions."""
        keys_to_remove = [k for k in self._states if k[0] == symbol]
        for key in keys_to_remove:
            del self._states[key]
        logger.debug("microstructure_feature_engine_symbol_reset", symbol=symbol)

    def _get_or_create_state(
        self, symbol: str, resolution: Resolution
    ) -> _SymbolMicroState:
        key = (symbol, resolution)
        if key not in self._states:
            self._states[key] = _SymbolMicroState(
                symbol=symbol, resolution=resolution
            )
            logger.debug(
                "microstructure_state_created",
                symbol=symbol,
                resolution=resolution.value,
            )
        return self._states[key]

    def tracked_symbols(self) -> list[str]:
        """Return unique symbols currently tracked."""
        return list({sym for sym, _ in self._states})

    def state_count(self) -> int:
        """Return the number of active (symbol, resolution) state objects."""
        return len(self._states)