"""
MomentumStrategy — intraday trend-following strategy.

Entry logic
───────────
A long entry is triggered when all of the following hold:
  1. Regime is ``TRENDING_BULL`` or ``TRENDING_BEAR`` (side-matched).
  2. ``SignalEvent.direction`` is LONG (for bull) or SHORT (for bear).
  3. Ensemble confidence >= ``min_confidence``.
  4. EMA cross confirms direction (ema_cross > 0 for long, < 0 for short).
  5. RSI is not overbought (< ``rsi_ob``) for long, not oversold (> ``rsi_os``)
     for short.
  6. Volume ratio >= ``min_volume_ratio`` (confirms participation).
  7. Sentiment is not strongly opposed (if reliable).
  8. Session is not in the no-new-entry window.

Exit logic
──────────
  - FLAT signal from ensemble with prior open intent → emit EXIT request.
  - Regime change away from a trending regime → emit EXIT request.
  - RSI crosses into extreme zone → emit EXIT request (pre-risk stop hint).

The strategy tracks a single open ``OrderRequest`` intent per symbol.
It does NOT track actual filled positions — that is the risk/portfolio
layer's responsibility.  It tracks *intent* — whether it has recently
emitted an ENTER and not yet emitted an EXIT.
"""

from __future__ import annotations

from datetime import time as dtime, timezone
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

# Regimes where momentum strategy is active
_MOMENTUM_REGIMES: list[RegimeLabel] = [
    RegimeLabel.TRENDING_BULL,
    RegimeLabel.TRENDING_BEAR,
]

_DEFAULT_MIN_CONFIDENCE: float = 0.55
_DEFAULT_RSI_OB: float = 72.0
_DEFAULT_RSI_OS: float = 28.0
_DEFAULT_MIN_VOLUME_RATIO: float = 1.1
_DEFAULT_SENTIMENT_VETO: float = -0.4
_DEFAULT_FEATURE_WINDOW: int = 20
_DEFAULT_NO_ENTRY_MINUTES: int = 20


def _safe_get(series: pd.Series, col: str, default: float = 0.0) -> float:
    """Return float value of *col* from *series*, or *default* on any error."""
    try:
        val = series.get(col, default)
        if val is None:
            return default
        import math
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


class MomentumStrategy(BaseStrategy):
    """
    Intraday momentum strategy, active in trending regimes.

    Args:
        strategy_id:         Unique identifier.
        context:             Shared ``StrategyContext``.
        symbols:             Symbols to trade.
        resolutions:         Resolutions to react to (typically [M1, M5]).
        min_confidence:      Minimum ensemble signal confidence to enter.
        rsi_ob:              RSI overbought gate for long entries.
        rsi_os:              RSI oversold gate for short entries.
        min_volume_ratio:    Minimum volume ratio for entry confirmation.
        sentiment_veto:      Sentiment score below which a long entry is vetoed
                             (and above ``-sentiment_veto`` for shorts).
        feature_window:      Number of bars to fetch from FeatureStore.
        no_entry_minutes:    No new entries within this many minutes of close.
        session_close:       UTC time of session close.
    """

    def __init__(
        self,
        strategy_id: str,
        context: StrategyContext,
        symbols: list[str],
        resolutions: list[Resolution],
        min_confidence: float = _DEFAULT_MIN_CONFIDENCE,
        rsi_ob: float = _DEFAULT_RSI_OB,
        rsi_os: float = _DEFAULT_RSI_OS,
        min_volume_ratio: float = _DEFAULT_MIN_VOLUME_RATIO,
        sentiment_veto: float = _DEFAULT_SENTIMENT_VETO,
        feature_window: int = _DEFAULT_FEATURE_WINDOW,
        no_entry_minutes: int = _DEFAULT_NO_ENTRY_MINUTES,
        session_close: dtime = dtime(21, 0, tzinfo=timezone.utc),
    ) -> None:
        super().__init__(
            strategy_id=strategy_id,
            context=context,
            symbols=symbols,
            resolutions=resolutions,
            active_regimes=_MOMENTUM_REGIMES,
        )
        self._min_confidence = min_confidence
        self._rsi_ob = rsi_ob
        self._rsi_os = rsi_os
        self._min_volume_ratio = min_volume_ratio
        self._sentiment_veto = sentiment_veto
        self._feature_window = feature_window
        self._no_entry_minutes = no_entry_minutes
        self._session_close = session_close

        # Per-symbol open intent tracking: Side or None (flat).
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
        """
        Evaluate the signal and return an ``OrderRequest`` or ``None``.

        ``SignalDirection.FLAT`` is treated as a potential exit trigger,
        never as an error.
        """
        if not self._enabled:
            return None

        if symbol not in self._symbols or resolution not in self._resolutions:
            return None

        regime = self._get_regime(symbol, resolution)

        # FLAT signal — check for exit regardless of regime
        if signal.direction == SignalDirection.FLAT:
            return self._handle_flat(symbol, signal)

        # Not in a momentum regime — no entry; still handle potential exit
        if not self.is_regime_eligible(regime):
            return self._handle_flat(symbol, signal)

        # Regime-direction consistency: only trade with the trend
        side = self._direction_to_side(signal.direction, regime)
        if side is None:
            return self._handle_flat(symbol, signal)

        # Confidence gate
        if signal.confidence < self._min_confidence:
            return None

        # Feature-based filters
        df = self._get_features(symbol, resolution, self._feature_window)
        if df.empty:
            return None

        last = df.iloc[-1]
        if not self._passes_technical_filters(last, side):
            return None

        # Sentiment gate
        if not self._passes_sentiment_gate(symbol, side):
            return None

        # No-entry window check (shared utility — timezone-safe)
        if signal.bar_close is not None and in_no_entry_window(
            signal.bar_close, self._session_close, self._no_entry_minutes
        ):
            self._log.debug(
                "momentum_no_entry_window",
                symbol=symbol,
                bar_close=str(signal.bar_close),
            )
            return None

        # Avoid re-entering on the same side
        if self._open_intent.get(symbol) == side:
            return None

        # Compute stop before updating intent state
        atr = _safe_get(last, "atr", 0.0)
        close = _safe_get(last, "close", 0.0)
        stop_price = self._compute_stop(close, side, atr)

        self._open_intent[symbol] = side
        self._log.info(
            "momentum_enter",
            symbol=symbol,
            side=side.value,
            confidence=signal.confidence,
            regime=signal.regime,
            ema_cross=_safe_get(last, "ema_cross"),
            rsi=_safe_get(last, "rsi"),
            vol_ratio=_safe_get(last, "volume_ratio"),
        )

        return self._make_request(
            symbol=symbol,
            side=side,
            intent=TradeIntent.ENTER,
            signal=signal,
            stop_price=stop_price if stop_price > 0 else None,
            notes=(
                f"momentum_enter"
                f"|ema_cross={_safe_get(last, 'ema_cross'):.4f}"
                f"|rsi={_safe_get(last, 'rsi'):.1f}"
                f"|vol_ratio={_safe_get(last, 'volume_ratio'):.2f}"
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
        """Exit if regime transitions out of a trending state."""
        if symbol not in self._symbols or resolution not in self._resolutions:
            return None

        if new_regime not in _MOMENTUM_REGIMES:
            return self._emit_exit_if_open(
                symbol, resolution, reason="regime_exit"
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
        """
        Handle a FLAT or ineligible signal.

        If we have an open intent, a FLAT signal means conviction has
        dropped — emit EXIT with the correct side captured before clearing.
        """
        current_side = self._open_intent.get(symbol)
        if current_side is None:
            return None

        # Capture side BEFORE clearing state
        self._open_intent[symbol] = None
        self._log.info(
            "momentum_exit_on_flat",
            symbol=symbol,
            direction=signal.direction.value,
            confidence=signal.confidence,
            exiting_side=current_side.value,
        )
        return self._make_request(
            symbol=symbol,
            side=current_side,          # ← correct side, not hardcoded
            intent=TradeIntent.EXIT,
            signal=signal,
            notes=f"momentum_exit|reason=flat_signal|side={current_side.value}",
        )

    def _emit_exit_if_open(
        self,
        symbol: str,
        resolution: Resolution,
        reason: str = "",
    ) -> Optional[OrderRequest]:
        """Emit a synthetic EXIT request if we have an open intent."""
        current_side = self._open_intent.get(symbol)
        if current_side is None:
            return None

        # Capture side BEFORE clearing state
        self._open_intent[symbol] = None
        self._log.info(
            "momentum_exit_synthetic",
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
            notes=f"momentum_exit|reason={reason}|side={current_side.value}",
        )

    def _direction_to_side(
        self,
        direction: SignalDirection,
        regime: RegimeLabel,
    ) -> Optional[Side]:
        """
        Map signal direction to a tradeable side given the regime.

        Only goes long in TRENDING_BULL and short in TRENDING_BEAR.
        A contra-trend signal (e.g. LONG in TRENDING_BEAR) returns ``None``.
        """
        if direction == SignalDirection.LONG and regime == RegimeLabel.TRENDING_BULL:
            return Side.LONG
        if direction == SignalDirection.SHORT and regime == RegimeLabel.TRENDING_BEAR:
            return Side.SHORT
        return None

    def _passes_technical_filters(self, last: pd.Series, side: Side) -> bool:
        """Validate EMA cross, RSI, and volume ratio filters."""
        ema_cross = _safe_get(last, "ema_cross")
        rsi = _safe_get(last, "rsi", 50.0)
        vol_ratio = _safe_get(last, "volume_ratio", 1.0)

        if vol_ratio < self._min_volume_ratio:
            return False

        if side == Side.LONG:
            return ema_cross > 0 and rsi < self._rsi_ob
        return ema_cross < 0 and rsi > self._rsi_os

    def _passes_sentiment_gate(self, symbol: str, side: Side) -> bool:
        """Veto entry if sentiment strongly opposes the trade direction."""
        s_score, _, reliable = self._get_sentiment(symbol)
        if not reliable:
            return True  # No reliable sentiment — do not veto

        if side == Side.LONG and s_score < self._sentiment_veto:
            self._log.debug(
                "momentum_sentiment_veto_long",
                symbol=symbol,
                sentiment=s_score,
            )
            return False
        if side == Side.SHORT and s_score > -self._sentiment_veto:
            self._log.debug(
                "momentum_sentiment_veto_short",
                symbol=symbol,
                sentiment=s_score,
            )
            return False
        return True

    @staticmethod
    def _compute_stop(close: float, side: Side, atr: float) -> float:
        """Compute an ATR-based stop price. Returns 0.0 if inputs invalid."""
        if close <= 0 or atr <= 0:
            return 0.0
        multiplier = 1.5
        if side == Side.LONG:
            return round(close - multiplier * atr, 4)
        return round(close + multiplier * atr, 4)