"""
TechnicalFeatureEngine — stateful streaming technical feature computation.

Computes a rich set of OHLCV-derived features incrementally (one bar at a time)
using per-symbol, per-resolution accumulators.  All indicators update in O(1)
or O(window) amortised time — no full-window recompute on each bar.

Features computed per bar:
  Price / return features:
    - ``close``              — raw close price
    - ``log_return``         — log(close_t / close_{t-1}); 0.0 on first bar
    - ``hl_range``           — (high - low) / close  (normalised intrabar range)
    - ``close_open_return``  — (close - open) / open

  EMA family:
    - ``ema_fast``           — EMA(close, fast_period)
    - ``ema_slow``           — EMA(close, slow_period)
    - ``ema_cross``          — ema_fast - ema_slow
    - ``price_vs_ema_fast``  — (close - ema_fast) / ema_fast

  VWAP:
    - ``vwap``               — session VWAP (resets at UTC date boundary)
    - ``price_vs_vwap``      — (close - vwap) / vwap

  Bollinger Bands (SMA-based):
    - ``bb_mid``             — SMA(close, bb_period)
    - ``bb_upper``           — bb_mid + bb_mult * std(close, bb_period)
    - ``bb_lower``           — bb_mid - bb_mult * std(close, bb_period)
    - ``bb_pct_b``           — (close - bb_lower) / (bb_upper - bb_lower)
    - ``bb_width``           — (bb_upper - bb_lower) / bb_mid

  ATR / volatility:
    - ``atr``                — Average True Range (SMA seed → Wilder smoothing)
    - ``atr_pct``            — atr / close
    - ``rolling_vol``        — std(log_return, vol_period) annualised

  RSI:
    - ``rsi``                — RSI(close, rsi_period) [0, 100]
                               (SMA seed → Wilder smoothing)

  Volume:
    - ``volume``             — raw volume
    - ``volume_ratio``       — volume / SMA(volume, volume_period)
    - ``log_volume``         — log(1 + volume)

ATR and RSI both use an SMA(period) seed before switching to Wilder's
exponential smoothing.  This matches the standard TA implementation and
ensures the indicators are meaningful from bar ``period + 1`` onward.

Publishes ``FeatureReadyEvent`` on ``Topic.FEATURE_READY`` via the ``EventBus``
after every bar, once warm-up is satisfied.

Subscribes to ``Topic.RAW_BAR`` via the injected ``EventBus``.

Usage::

    engine = TechnicalFeatureEngine(
        event_bus=bus,
        feature_store=store,
        resolutions=[Resolution.M1, Resolution.M5],
    )
    engine.register()   # subscribes to Topic.RAW_BAR
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
import structlog

from intraday_bot.core.event_bus import EventBus
from intraday_bot.core.events import (
    BarReadyEvent,
    FeatureReadyEvent,
    Resolution,
    Topic,
)
from intraday_bot.features.feature_store import FeatureStore

logger: structlog.BoundLogger = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Configuration defaults
# ---------------------------------------------------------------------------

_DEFAULT_EMA_FAST: int = 9
_DEFAULT_EMA_SLOW: int = 21
_DEFAULT_BB_PERIOD: int = 20
_DEFAULT_BB_MULT: float = 2.0
_DEFAULT_ATR_PERIOD: int = 14
_DEFAULT_RSI_PERIOD: int = 14
_DEFAULT_VOL_PERIOD: int = 20
_DEFAULT_VOLUME_PERIOD: int = 20
_DEFAULT_WARMUP_BARS: int = 30

# Annualisation factor for log-return volatility per resolution.
_ANNUALISATION: dict[Resolution, float] = {
    Resolution.S1:  math.sqrt(252 * 390 * 60),
    Resolution.M1:  math.sqrt(252 * 390),
    Resolution.M5:  math.sqrt(252 * 78),
    Resolution.M15: math.sqrt(252 * 26),
    Resolution.H1:  math.sqrt(252 * 6.5),
}


# ---------------------------------------------------------------------------
# Per-symbol, per-resolution accumulator
# ---------------------------------------------------------------------------


@dataclass
class _TechnicalAccumulator:
    """
    Stateful incremental accumulator for all technical indicators.

    ATR and RSI both require an SMA(period) seed before Wilder's exponential
    smoothing begins.  During the seed phase the features are ``NaN``.
    """

    symbol: str
    resolution: Resolution
    ema_fast_period: int
    ema_slow_period: int
    bb_period: int
    bb_mult: float
    atr_period: int
    rsi_period: int
    vol_period: int
    volume_period: int

    # General state
    bar_count: int = field(default=0, init=False)
    prev_close: Optional[float] = field(default=None, init=False)

    # EMA state
    ema_fast: Optional[float] = field(default=None, init=False)
    ema_slow: Optional[float] = field(default=None, init=False)

    # ATR: seed buffer → Wilder smoothing
    atr: Optional[float] = field(default=None, init=False)
    _atr_seed_trs: list[float] = field(default_factory=list, init=False, repr=False)

    # RSI: seed buffer → Wilder smoothing
    _avg_gain: Optional[float] = field(default=None, init=False, repr=False)
    _avg_loss: Optional[float] = field(default=None, init=False, repr=False)
    _rsi_seed_gains: list[float] = field(default_factory=list, init=False, repr=False)
    _rsi_seed_losses: list[float] = field(default_factory=list, init=False, repr=False)

    # Session VWAP
    _vwap_cum_pv: float = field(default=0.0, init=False, repr=False)
    _vwap_cum_vol: float = field(default=0.0, init=False, repr=False)
    _vwap_session_date: Optional[str] = field(default=None, init=False, repr=False)

    # Rolling windows
    _close_window: deque = field(init=False, repr=False)
    _log_return_window: deque = field(init=False, repr=False)
    _volume_window: deque = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._close_window = deque(maxlen=self.bb_period)
        self._log_return_window = deque(maxlen=self.vol_period)
        self._volume_window = deque(maxlen=self.volume_period)

    def reset_vwap(self) -> None:
        """Reset cumulative VWAP — called at the UTC date boundary."""
        self._vwap_cum_pv = 0.0
        self._vwap_cum_vol = 0.0

    def on_bar(self, event: BarReadyEvent) -> pd.Series:
        """
        Update all accumulators with a new bar and return a feature ``pd.Series``.

        Args:
            event: Completed ``BarReadyEvent`` for this accumulator's
                   symbol and resolution.

        Returns:
            ``pd.Series`` of feature values indexed by feature name.
            ``name`` is set to ``event.bar_close`` for use as a time index.
        """
        o = float(event.open)
        h = float(event.high)
        lw = float(event.low)   # 'l' shadows built-in; use 'lw'
        c = float(event.close)
        v = float(event.volume)
        bar_date = event.bar_open.strftime("%Y-%m-%d")

        # Session VWAP reset
        if bar_date != self._vwap_session_date:
            self.reset_vwap()
            self._vwap_session_date = bar_date

        # ----------------------------------------------------------------
        # Log return — guard against zero/negative prices and missing prev
        # ----------------------------------------------------------------
        if self.prev_close is not None and self.prev_close > 0.0 and c > 0.0:
            try:
                log_ret = math.log(c / self.prev_close)
            except ValueError:
                log_ret = 0.0
        else:
            log_ret = 0.0
        self._log_return_window.append(log_ret)

        # ----------------------------------------------------------------
        # EMA (seeds to first close; no warm-up period required)
        # ----------------------------------------------------------------
        k_fast = 2.0 / (self.ema_fast_period + 1)
        k_slow = 2.0 / (self.ema_slow_period + 1)
        if self.ema_fast is None:
            self.ema_fast = c
            self.ema_slow = c
        else:
            self.ema_fast = c * k_fast + self.ema_fast * (1.0 - k_fast)
            self.ema_slow = c * k_slow + self.ema_slow * (1.0 - k_slow)

        ema_fast_val: float = self.ema_fast  # guaranteed not None here
        ema_slow_val: float = self.ema_slow

        # ----------------------------------------------------------------
        # ATR — SMA seed for first atr_period TRs, then Wilder smoothing
        # ----------------------------------------------------------------
        if self.prev_close is not None:
            tr = max(
                h - lw,
                abs(h - self.prev_close),
                abs(lw - self.prev_close),
            )
        else:
            tr = h - lw

        if self.atr is None:
            # Accumulate seed TRs until we have atr_period values
            self._atr_seed_trs.append(tr)
            if len(self._atr_seed_trs) >= self.atr_period:
                self.atr = float(np.mean(self._atr_seed_trs))
                self._atr_seed_trs.clear()
            atr_val = float("nan")
        else:
            self.atr = (self.atr * (self.atr_period - 1) + tr) / self.atr_period
            atr_val = self.atr

        atr_pct = atr_val / c if (not math.isnan(atr_val) and c > 0.0) else float("nan")

        # ----------------------------------------------------------------
        # RSI — SMA seed for first rsi_period changes, then Wilder smoothing
        # ----------------------------------------------------------------
        rsi_val = float("nan")
        if self.prev_close is not None:
            change = c - self.prev_close
            gain = max(change, 0.0)
            loss = max(-change, 0.0)

            if self._avg_gain is None:
                # Still in seed phase
                self._rsi_seed_gains.append(gain)
                self._rsi_seed_losses.append(loss)
                if len(self._rsi_seed_gains) >= self.rsi_period:
                    self._avg_gain = float(np.mean(self._rsi_seed_gains))
                    self._avg_loss = float(np.mean(self._rsi_seed_losses))
                    self._rsi_seed_gains.clear()
                    self._rsi_seed_losses.clear()
            else:
                # Wilder smoothing
                self._avg_gain = (
                    self._avg_gain * (self.rsi_period - 1) + gain
                ) / self.rsi_period
                self._avg_loss = (
                    self._avg_loss * (self.rsi_period - 1) + loss
                ) / self.rsi_period

            if self._avg_gain is not None and self._avg_loss is not None:
                if self._avg_loss == 0.0:
                    rsi_val = 100.0
                else:
                    rs = self._avg_gain / self._avg_loss
                    rsi_val = 100.0 - 100.0 / (1.0 + rs)

        # ----------------------------------------------------------------
        # Bollinger Bands (SMA + rolling std)
        # ----------------------------------------------------------------
        self._close_window.append(c)
        bb_mid = float("nan")
        bb_upper = float("nan")
        bb_lower = float("nan")
        bb_pct_b = float("nan")
        bb_width = float("nan")

        if len(self._close_window) >= self.bb_period:
            arr = np.array(self._close_window, dtype=float)
            bb_mid = float(arr.mean())
            bb_std = float(arr.std(ddof=1))
            bb_upper = bb_mid + self.bb_mult * bb_std
            bb_lower = bb_mid - self.bb_mult * bb_std
            band_width = bb_upper - bb_lower
            if band_width > 0.0:
                bb_pct_b = (c - bb_lower) / band_width
            if bb_mid > 0.0:
                bb_width = band_width / bb_mid

        # ----------------------------------------------------------------
        # Rolling volatility (annualised)
        # ----------------------------------------------------------------
        rolling_vol = float("nan")
        if len(self._log_return_window) >= self.vol_period:
            ann_factor = _ANNUALISATION.get(self.resolution, math.sqrt(252 * 390))
            rolling_vol = float(
                np.std(list(self._log_return_window), ddof=1) * ann_factor
            )

        # ----------------------------------------------------------------
        # VWAP (session-cumulative, typical-price weighted)
        # ----------------------------------------------------------------
        if v > 0.0:
            typical = (h + lw + c) / 3.0
            self._vwap_cum_pv += typical * v
            self._vwap_cum_vol += v
        vwap_val = (
            self._vwap_cum_pv / self._vwap_cum_vol
            if self._vwap_cum_vol > 0.0
            else c
        )

        # ----------------------------------------------------------------
        # Volume features
        # ----------------------------------------------------------------
        self._volume_window.append(v)
        vol_sma = float(np.mean(list(self._volume_window))) if self._volume_window else v
        volume_ratio = v / vol_sma if vol_sma > 0.0 else 1.0
        log_volume = math.log1p(v)

        # ----------------------------------------------------------------
        # Derived / normalised price features
        # — use explicit None checks, never truthiness, for float fields
        # ----------------------------------------------------------------
        hl_range = (h - lw) / c if c > 0.0 else 0.0
        close_open_ret = (c - o) / o if o > 0.0 else 0.0
        ema_cross = ema_fast_val - ema_slow_val
        price_vs_ema_fast = (
            (c - ema_fast_val) / ema_fast_val
            if ema_fast_val > 0.0
            else 0.0
        )
        price_vs_vwap = (c - vwap_val) / vwap_val if vwap_val > 0.0 else 0.0

        # ----------------------------------------------------------------
        # Advance state for next bar
        # ----------------------------------------------------------------
        self.prev_close = c
        self.bar_count += 1

        # ----------------------------------------------------------------
        # Assemble feature series
        # ----------------------------------------------------------------
        features: dict[str, float] = {
            # Price / return
            "close": c,
            "log_return": log_ret,
            "hl_range": hl_range,
            "close_open_return": close_open_ret,
            # EMA
            "ema_fast": ema_fast_val,
            "ema_slow": ema_slow_val,
            "ema_cross": ema_cross,
            "price_vs_ema_fast": price_vs_ema_fast,
            # VWAP
            "vwap": vwap_val,
            "price_vs_vwap": price_vs_vwap,
            # Bollinger Bands
            "bb_mid": bb_mid,
            "bb_upper": bb_upper,
            "bb_lower": bb_lower,
            "bb_pct_b": bb_pct_b,
            "bb_width": bb_width,
            # ATR
            "atr": atr_val,
            "atr_pct": atr_pct,
            # Volatility
            "rolling_vol": rolling_vol,
            # RSI
            "rsi": rsi_val,
            # Volume
            "volume": v,
            "volume_ratio": volume_ratio,
            "log_volume": log_volume,
        }

        return pd.Series(features, name=event.bar_close, dtype=float)


# ---------------------------------------------------------------------------
# Feature engine
# ---------------------------------------------------------------------------


class TechnicalFeatureEngine:
    """
    Stateful streaming technical feature engine.

    Subscribes to ``Topic.RAW_BAR`` on the ``EventBus`` and computes a
    technical feature vector for each bar.  Pushes the result into the shared
    ``FeatureStore`` and publishes a ``FeatureReadyEvent`` on
    ``Topic.FEATURE_READY`` once warm-up is satisfied.

    Handler convention: ``on_bar`` is a plain synchronous method.  If the
    ``EventBus`` dispatcher is async (``await handler(event)``), wrap via
    ``register()``'s lambda.  See ``register()`` for details.

    Args:
        event_bus:      Shared ``EventBus``.
        feature_store:  Shared ``FeatureStore`` to push feature rows into.
        resolutions:    Resolutions to process.
        warmup_bars:    Minimum bars before ``FeatureReadyEvent`` is emitted.
        ema_fast:       Fast EMA period.
        ema_slow:       Slow EMA period.
        bb_period:      Bollinger Band SMA period.
        bb_mult:        Bollinger Band standard deviation multiplier.
        atr_period:     ATR period (Wilder's smoothing after SMA seed).
        rsi_period:     RSI period (Wilder's smoothing after SMA seed).
        vol_period:     Rolling log-return volatility window.
        volume_period:  Volume SMA window for volume_ratio.
    """

    def __init__(
        self,
        event_bus: EventBus,
        feature_store: FeatureStore,
        resolutions: list[Resolution],
        warmup_bars: int = _DEFAULT_WARMUP_BARS,
        ema_fast: int = _DEFAULT_EMA_FAST,
        ema_slow: int = _DEFAULT_EMA_SLOW,
        bb_period: int = _DEFAULT_BB_PERIOD,
        bb_mult: float = _DEFAULT_BB_MULT,
        atr_period: int = _DEFAULT_ATR_PERIOD,
        rsi_period: int = _DEFAULT_RSI_PERIOD,
        vol_period: int = _DEFAULT_VOL_PERIOD,
        volume_period: int = _DEFAULT_VOLUME_PERIOD,
    ) -> None:
        self._bus = event_bus
        self._store = feature_store
        self._resolutions: frozenset[Resolution] = frozenset(resolutions)
        self._warmup_bars = warmup_bars
        self._params: dict = dict(
            ema_fast_period=ema_fast,
            ema_slow_period=ema_slow,
            bb_period=bb_period,
            bb_mult=bb_mult,
            atr_period=atr_period,
            rsi_period=rsi_period,
            vol_period=vol_period,
            volume_period=volume_period,
        )
        self._accumulators: dict[tuple[str, Resolution], _TechnicalAccumulator] = {}
        logger.info(
            "technical_feature_engine_created",
            resolutions=[r.value for r in resolutions],
            warmup_bars=warmup_bars,
        )

    def register(self) -> None:
        """
        Subscribe to ``Topic.RAW_BAR`` on the ``EventBus``.

        The ``EventBus`` in Phase 1 dispatches handlers by calling
        ``handler(event)`` synchronously (enqueue-only publish, async consumer
        loop).  ``_handle_bar`` is therefore a plain synchronous method.
        If the bus is later changed to ``await handler(event)``, replace
        ``self._handle_bar`` with an async wrapper.
        """
        self._bus.subscribe(Topic.RAW_BAR, self._handle_bar)
        logger.info("technical_feature_engine_registered")

    def _handle_bar(self, event: BarReadyEvent) -> None:
        """
        Synchronous handler dispatched by the ``EventBus`` consumer loop.

        Separated from ``on_bar`` so the public ``on_bar`` API remains
        callable directly in tests without going through the bus.
        """
        self.on_bar(event)

    def on_bar(self, event: BarReadyEvent) -> None:
        """
        Process a single ``BarReadyEvent``.

        Ignored if the bar's resolution is not in ``self._resolutions``.
        Creates an accumulator lazily on first bar for a new symbol/resolution.

        Args:
            event: Incoming ``BarReadyEvent``.
        """
        if event.resolution not in self._resolutions:
            return

        key = (event.symbol, event.resolution)
        if key not in self._accumulators:
            self._accumulators[key] = _TechnicalAccumulator(
                symbol=event.symbol,
                resolution=event.resolution,
                **self._params,
            )
            logger.debug(
                "technical_accumulator_created",
                symbol=event.symbol,
                resolution=event.resolution.value,
            )

        acc = self._accumulators[key]
        try:
            row = acc.on_bar(event)
        except Exception:
            logger.exception(
                "technical_feature_computation_error",
                symbol=event.symbol,
                resolution=event.resolution.value,
                bar_open=event.bar_open.isoformat(),
            )
            return

        self._store.push(event.symbol, event.resolution, row)

        if self._store.warmup_ready(event.symbol, event.resolution, self._warmup_bars):
            try:
                feature_event = FeatureReadyEvent(
                    symbol=event.symbol,
                    resolution=event.resolution,
                    bar_close=event.bar_close,
                    feature_names=list(row.index),
                )
                self._bus.publish(Topic.FEATURE_READY, feature_event)
            except Exception:
                logger.exception(
                    "technical_feature_ready_publish_error",
                    symbol=event.symbol,
                    resolution=event.resolution.value,
                )

    def reset_symbol(self, symbol: str) -> None:
        """
        Remove all accumulators and store entries for *symbol*.

        Called at end-of-session by ``SessionGuard``.
        """
        keys_to_remove = [k for k in self._accumulators if k[0] == symbol]
        for key in keys_to_remove:
            del self._accumulators[key]
        self._store.clear_symbol(symbol)
        logger.debug("technical_feature_engine_symbol_reset", symbol=symbol)

    def accumulator_count(self) -> int:
        """Return the number of active accumulators."""
        return len(self._accumulators)