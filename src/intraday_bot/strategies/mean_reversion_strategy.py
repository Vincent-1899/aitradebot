"""
MeanReversionStrategy — intraday mean-reversion strategy.

Entry logic
───────────
A LONG entry (fade a down-move) is triggered when all of the following hold:
  1. Regime is ``MEAN_REVERTING`` or ``LOW_VOLATILITY``.
  2. ``SignalEvent.direction`` is LONG with confidence >= ``min_confidence``.
  3. ``price_vs_vwap`` < ``-entry_vwap_threshold`` (price below VWAP).
  4. ``bb_pct`` < ``bb_pct_lo`` (price in lower Bollinger band region).
  5. RSI < ``rsi_os`` (oversold — confirms exhaustion, not momentum).
  6. ATR is not excessively elevated (``atr_mult_gate`` guard).
  7. Session is not in the no-new-entry window.

SHORT entries mirror the above.

Exit logic
──────────
  - FLAT signal with open intent → EXIT (correct side captured).
  - ``price_vs_vwap`` crosses back to neutral via ``on_bar``.
  - Regime change to TRENDING → EXIT immediately.
  - RSI normalises back through 50 via ``on_bar``.

The strategy tracks one open intent per symbol; the risk layer tracks
actual fills.
"""

from __future__ import annotations

import math
from datetime import datetime, time as dtime, timezone
from typing import Optional

import pandas as pd
import structlog

from intraday_bot.core.events import RegimeLabel, Resolution, Side
from intraday_bot.signals.base_model import SignalDirection, SignalEvent
from intraday_bot.strategies.base_strategy import (
    BaseStrategy,
    OrderRequest,
    StrategyContext,
    TradeIntent,
    in_no_entry_window,
)

logger: structlog.BoundLogger = structlog.get_logger(__name__)

_REVERSION_REGIMES: list[RegimeLabel] = [
    RegimeLabel.MEAN_REVERTING,
    RegimeLabel.LOW_VOLATILITY,
]

_DEFAULT_MIN_CONFIDENCE: float = 0.50
_DEFAULT_ENTRY_VWAP_THRESHOLD: float = 0.003
_DEFAULT_EXIT_VWAP_THRESHOLD: float = 0.001
_DEFAULT_BB_PCT_LO: float = 0.20
_DEFAULT_BB_PCT_HI: float = 0.80
_DEFAULT_RSI_OS: float = 35.0
_DEFAULT_RSI_OB: float = 65.0
_DEFAULT_ATR_MULT_GATE: float = 2.5
_DEFAULT_FEATURE_WINDOW: int = 30
_DEFAULT_NO_ENTRY_MINUTES: int = 25
_ATR_HISTORY_BARS: int = 30


def _safe_get(series: pd.Series, col: str, default: float = 0.0) -> float:
    try:
        val = series.get(col, default)
        if val is None:
            return default
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


class MeanReversionStrategy(BaseStrategy):
    """
    Intraday mean-reversion strategy, active in ranging/low-volatility regimes.

    Args:
        strategy_id:            Unique identifier.
        context:                Shared ``StrategyContext``.
        symbols:                Symbols to trade.
        resolutions:            Resolutions to react to (typically [M5, M15]).
        min_confidence:         Minimum ensemble confidence to enter.
        entry_vwap_threshold:   Minimum |price_vs_vwap| for entry.
        exit_vwap_threshold:    |price_vs_vwap| below which to exit.
        bb_pct_lo:              Upper bound of BB-percentile for long entry.
        bb_pct_hi:              Lower bound of BB-percentile for short entry.
        rsi_os:                 RSI oversold threshold (long entry gate).
        rsi_ob:                 RSI overbought threshold (short entry gate).
        atr_mult_gate:          Block entry if current ATR > this × median ATR.
        feature_window:         Number of bars to fetch from FeatureStore.
        no_entry_minutes:       No new entries within this many minutes of close.
        session_close:          UTC time of session close.
    """

    def __init__(
        self,
        strategy_id: str,
        context: StrategyContext,
        symbols: list[str],
        resolutions: list[Resolution],
        min_confidence: float = _DEFAULT_MIN_CONFIDENCE,
        entry_vwap_threshold: float = _DEFAULT_ENTRY_VWAP_THRESHOLD,
        exit_vwap_threshold: float = _DEFAULT_EXIT_VWAP_THRESHOLD,
        bb_pct_lo: float = _DEFAULT_BB_PCT_LO,
        bb_pct_hi: float = _DEFAULT_BB_PCT_HI,
        rsi_os: float = _DEFAULT_RSI_OS,
        rsi_ob: float = _DEFAULT_RSI_OB,
        atr_mult_gate: float = _DEFAULT_ATR_MULT_GATE,
        feature_window: int = _DEFAULT_FEATURE_WINDOW,
        no_entry_minutes: int = _DEFAULT_NO_ENTRY_MINUTES,
        session_close: dtime = dtime(21, 0, tzinfo=timezone.utc),
    ) -> None:
        super().__init__(
            strategy_id=strategy_id,
            context=context,
            symbols=symbols,
            resolutions=resolutions,
            active_regimes=_REVERSION_REGIMES,
        )
        self._min_confidence = min_confidence
        self._entry_vwap_threshold = entry_vwap_threshold
        self._exit_vwap_threshold = exit_vwap_threshold
        self._bb_pct_lo = bb_pct_lo
        self._bb_pct_hi = bb_pct_hi
        self._rsi_os = rsi_os
        self._rsi_ob = rsi_ob
        self._atr_mult_gate = atr_mult_gate
        self._feature_window = feature_window
        self._no_entry_minutes = no_entry_minutes
        self._session_close = session_close

        self._open_intent: dict[str, Optional[Side]] = {}

    # ------------------------------------------------------------------
    # Primary signal handler
    # ------------------------------------------------------------------

    def on_signal(
        self,
        symbol: str,
        resolution: Resolution,
        signal: SignalEvent,
    ) -> Optional[OrderRequest]:
        if not self._enabled:
            return None

        if symbol not in self._symbols or resolution not in self._resolutions:
            return None

        regime = self._get_regime(symbol, resolution)

        if signal.direction == SignalDirection.FLAT:
            return self._handle_flat(symbol, signal)

        if not self.is_regime_eligible(regime):
            return self._handle_flat(symbol, signal)

        if signal.confidence < self._min_confidence:
            return None

        side = self._signal_to_side(signal.direction)
        if side is None:
            return None

        df = self._get_features(symbol, resolution, self._feature_window)
        if df.empty or len(df) < _ATR_HISTORY_BARS:
            return None

        last = df.iloc[-1]

        if not self._passes_entry_filters(last, df, side):
            return None

        if in_no_entry_window(
            signal.bar_close, self._session_close, self._no_entry_minutes
        ) if signal.bar_close is not None else False:
            return None

        # Flip detection: if opposite side is open, emit EXIT first
        current_side = self._open_intent.get(symbol)
        if current_side is not None and current_side != side:
            # Capture before clearing
            self._open_intent[symbol] = None
            self._log.info(
                "mean_reversion_exit_flip",
                symbol=symbol,
                prev_side=current_side.value,
                new_side=side.value,
            )
            return OrderRequest(
                strategy_id=self._strategy_id,
                symbol=symbol,
                side=current_side,      # ← correct exiting side
                intent=TradeIntent.EXIT,
                signal_score=signal.confidence,
                regime=signal.regime,
                resolution=resolution,
                notes=f"mean_reversion_exit|reason=flip|side={current_side.value}",
                signal_event=signal,
            )

        if current_side == side:
            return None  # Already in this side

        atr = _safe_get(last, "atr", 0.0)
        close = _safe_get(last, "close", 0.0)
        stop_price = self._compute_stop(close, side, atr)

        self._open_intent[symbol] = side
        self._log.info(
            "mean_reversion_enter",
            symbol=symbol,
            side=side.value,
            confidence=signal.confidence,
            regime=signal.regime,
            pvwap=_safe_get(last, "price_vs_vwap"),
            bb_pct=_safe_get(last, "bb_pct"),
            rsi=_safe_get(last, "rsi"),
        )

        return self._make_request(
            symbol=symbol,
            side=side,
            intent=TradeIntent.ENTER,
            signal=signal,
            stop_price=stop_price if stop_price > 0 else None,
            notes=(
                f"mean_reversion_enter"
                f"|pvwap={_safe_get(last, 'price_vs_vwap'):.4f}"
                f"|bb_pct={_safe_get(last, 'bb_pct'):.2f}"
                f"|rsi={_safe_get(last, 'rsi'):.1f}"
            ),
        )

    # ------------------------------------------------------------------
    # Regime change handler
    # ------------------------------------------------------------------

    def on_regime_change(
        self,
        symbol: str,
        resolution: Resolution,
        new_regime: RegimeLabel,
        prev_regime: RegimeLabel,
    ) -> Optional[OrderRequest]:
        """Exit immediately on transition to a trending regime."""
        if symbol not in self._symbols or resolution not in self._resolutions:
            return None  # ← fix RT2: guard resolution too

        if new_regime in (RegimeLabel.TRENDING_BULL, RegimeLabel.TRENDING_BEAR):
            return self._emit_exit_if_open(
                symbol, resolution, reason="regime_trending"
            )
        return None

    # ------------------------------------------------------------------
    # Bar-level exit check (called by router on FEATURE_READY)
    # ------------------------------------------------------------------

    def on_bar(
        self,
        symbol: str,
        resolution: Resolution,
        bar_close: datetime,
    ) -> Optional[OrderRequest]:
        """
        Check for VWAP reversion or RSI normalisation on each bar.

        Called by the router on every ``FEATURE_READY`` event.
        """
        if symbol not in self._symbols or resolution not in self._resolutions:
            return None

        current_side = self._open_intent.get(symbol)
        if current_side is None:
            return None

        df = self._get_features(symbol, resolution, 3)
        if df.empty:
            return None

        last = df.iloc[-1]
        pvwap = _safe_get(last, "price_vs_vwap")
        rsi = _safe_get(last, "rsi", 50.0)

        if abs(pvwap) < self._exit_vwap_threshold:
            return self._emit_exit_if_open(
                symbol, resolution, reason="vwap_reversion"
            )

        if current_side == Side.LONG and rsi > 50.0:
            return self._emit_exit_if_open(
                symbol, resolution, reason="rsi_normalized_long"
            )
        if current_side == Side.SHORT and rsi < 50.0:
            return self._emit_exit_if_open(
                symbol, resolution, reason="rsi_normalized_short"
            )

        return None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _handle_flat(
        self,
        symbol: str,
        signal: SignalEvent,
    ) -> Optional[OrderRequest]:
        """Emit EXIT if we have an open intent when a FLAT arrives."""
        current_side = self._open_intent.get(symbol)
        if current_side is None:
            return None

        # Capture side BEFORE clearing
        self._open_intent[symbol] = None
        self._log.info(
            "mean_reversion_exit_on_flat",
            symbol=symbol,
            exiting_side=current_side.value,
        )
        return self._make_request(
            symbol=symbol,
            side=current_side,          # ← correct side, not a fallback
            intent=TradeIntent.EXIT,
            signal=signal,
            notes=f"mean_reversion_exit|reason=flat_signal|side={current_side.value}",
        )

    def _emit_exit_if_open(
        self,
        symbol: str,
        resolution: Resolution,
        reason: str = "",
    ) -> Optional[OrderRequest]:
        current_side = self._open_intent.get(symbol)
        if current_side is None:
            return None

        # Capture side BEFORE clearing
        self._open_intent[symbol] = None
        self._log.info(
            "mean_reversion_exit_synthetic",
            symbol=symbol,
            side=current_side.value,
            reason=reason,
        )
        return OrderRequest(
            strategy_id=self._strategy_id,
            symbol=symbol,
            side=current_side,          # ← correct side
            intent=TradeIntent.EXIT,
            signal_score=0.0,
            regime=None,
            resolution=resolution,
            notes=f"mean_reversion_exit|reason={reason}|side={current_side.value}",
        )

    def _passes_entry_filters(
        self,
        last: pd.Series,
        df: pd.DataFrame,
        side: Side,
    ) -> bool:
        pvwap = _safe_get(last, "price_vs_vwap")
        bb_pct = _safe_get(last, "bb_pct", 0.5)
        rsi = _safe_get(last, "rsi", 50.0)
        atr = _safe_get(last, "atr", 0.0)

        # ATR spike gate — conservative: if ATR data is absent, block entry
        if "atr" not in df.columns:
            self._log.warning(
                "mean_reversion_atr_column_missing_blocking_entry",
                symbol=last.get("symbol", "?"),
            )
            return False  # ← fixed R2: absent ATR data now blocks, not passes

        atr_col = df["atr"].dropna()
        if len(atr_col) >= 5:
            median_atr = float(atr_col.median())
            if median_atr > 0 and atr > self._atr_mult_gate * median_atr:
                return False

        if side == Side.LONG:
            return (
                pvwap < -self._entry_vwap_threshold
                and bb_pct < self._bb_pct_lo
                and rsi < self._rsi_os
            )
        return (
            pvwap > self._entry_vwap_threshold
            and bb_pct > self._bb_pct_hi
            and rsi > self._rsi_ob
        )

    @staticmethod
    def _signal_to_side(direction: SignalDirection) -> Optional[Side]:
        if direction == SignalDirection.LONG:
            return Side.LONG
        if direction == SignalDirection.SHORT:
            return Side.SHORT
        return None

    @staticmethod
    def _compute_stop(close: float, side: Side, atr: float) -> float:
        if close <= 0 or atr <= 0:
            return 0.0
        multiplier = 1.2
        if side == Side.LONG:
            return round(close - multiplier * atr, 4)
        return round(close + multiplier * atr, 4)