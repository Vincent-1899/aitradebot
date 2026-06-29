"""
PositionSizer — computes practical intraday position sizes.

Sizing model
────────────
Uses a fixed-fractional (risk-per-trade) approach:

    stop_distance = |entry_price - stop_price|
    base_qty      = (equity × risk_fraction) / stop_distance

Optional confidence scaling:
    scaled_qty = base_qty × scale_factor(confidence)
    where scale_factor maps [min_confidence, 1.0] → [min_scale, 1.0].

Result is clamped to:
    - max_qty_per_trade (absolute share/contract cap)
    - max_notional_per_trade / entry_price (notional cap)
    - min_qty (floor; returns 0 if below min)

Volatility ATR guard:
    If the stop_distance implies an ATR multiple above
    ``max_atr_stop_multiple``, the request is rejected (returns 0).
    This prevents sizing into illiquid or gapping instruments.

All returned quantities are floats.  Integer rounding (for equities) or
lot-size quantisation (for futures/crypto) is the execution layer's
responsibility.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import structlog

logger: structlog.BoundLogger = structlog.get_logger(__name__)

_DEFAULT_RISK_FRACTION: float = 0.01      # 1% of equity per trade
_DEFAULT_MAX_QTY: float = 5_000.0
_DEFAULT_MIN_QTY: float = 1.0
_DEFAULT_MAX_NOTIONAL: float = 50_000.0
_DEFAULT_MAX_ATR_STOP_MULT: float = 3.0
_DEFAULT_MIN_CONFIDENCE: float = 0.50
_DEFAULT_MIN_SCALE: float = 0.50          # min qty scale at min_confidence


@dataclass(frozen=True)
class SizingResult:
    """
    Result of a position sizing calculation.

    Attributes:
        qty:           Approved quantity (0.0 = rejected).
        approved:      ``True`` if qty > 0.
        stop_distance: Computed ``|entry - stop|`` used in the calculation.
        risk_amount:   ``equity × risk_fraction`` dollar risk budget.
        rejection_reason: Human-readable reason if approved is ``False``.
    """
    qty: float
    approved: bool
    stop_distance: float
    risk_amount: float
    rejection_reason: str = ""


class PositionSizer:
    """
    Fixed-fractional position sizer with optional confidence scaling.
    """

    def __init__(
        self,
        risk_fraction: float = _DEFAULT_RISK_FRACTION,
        max_qty_per_trade: float = _DEFAULT_MAX_QTY,
        min_qty: float = _DEFAULT_MIN_QTY,
        max_notional_per_trade: float = _DEFAULT_MAX_NOTIONAL,
        max_atr_stop_multiple: Optional[float] = _DEFAULT_MAX_ATR_STOP_MULT,
        min_confidence: float = _DEFAULT_MIN_CONFIDENCE,
        min_scale: float = _DEFAULT_MIN_SCALE,
        max_risk_pct: Optional[float] = None,
        max_position_pct: Optional[float] = None,
    ) -> None:
        if max_risk_pct is not None:
            risk_fraction = max_risk_pct

        if not 0 < risk_fraction <= 0.25:
            raise ValueError(
                f"risk_fraction must be in (0, 0.25]; got {risk_fraction}."
            )

        if max_position_pct is not None and not 0 < max_position_pct <= 1.0:
            raise ValueError(
                f"max_position_pct must be in (0, 1.0]; got {max_position_pct}."
            )

        self._risk_fraction = risk_fraction
        self._max_qty = max_qty_per_trade
        self._min_qty = min_qty
        self._max_notional = max_notional_per_trade
        self._max_atr_mult = max_atr_stop_multiple
        self._min_confidence = min_confidence
        self._min_scale = min_scale
        self._max_position_pct = max_position_pct

        logger.info(
            "position_sizer_created",
            risk_fraction=risk_fraction,
            max_qty=max_qty_per_trade,
            max_notional=max_notional_per_trade,
            max_atr_stop_multiple=max_atr_stop_multiple,
            max_position_pct=max_position_pct,
        )

    def compute(
        self,
        equity: float,
        entry_price: float,
        stop_price: float,
        confidence: float = 1.0,
        atr: Optional[float] = None,
        raw_qty_override: Optional[float] = None,
    ) -> SizingResult:
        """
        Compute the approved position size.
        """
        if equity <= 0:
            return self._reject("equity_nonpositive")
        if entry_price <= 0:
            return self._reject("entry_price_nonpositive")

        stop_distance = abs(entry_price - stop_price)
        if stop_distance <= 0:
            return self._reject("stop_distance_zero")

        if self._max_atr_mult is not None and atr is not None and atr > 0:
            if stop_distance > self._max_atr_mult * atr:
                return self._reject(
                    f"stop_distance_exceeds_{self._max_atr_mult}x_atr",
                    stop_distance=stop_distance,
                )

        risk_amount = equity * self._risk_fraction

        if raw_qty_override is not None:
            base_qty = float(raw_qty_override)
        else:
            base_qty = risk_amount / stop_distance

        scale = self._confidence_scale(confidence)
        scaled_qty = base_qty * scale

        qty = min(scaled_qty, self._max_qty)

        if entry_price > 0:
            notional_cap_qty = self._max_notional / entry_price
            qty = min(qty, notional_cap_qty)

        if self._max_position_pct is not None and entry_price > 0:
            position_cap_qty = (equity * self._max_position_pct) / entry_price
            qty = min(qty, position_cap_qty)

        if qty < self._min_qty:
            return self._reject(
                "qty_below_minimum",
                stop_distance=stop_distance,
                risk_amount=risk_amount,
            )

        logger.debug(
            "position_sizer_computed",
            equity=equity,
            entry_price=entry_price,
            stop_distance=stop_distance,
            risk_amount=risk_amount,
            confidence=confidence,
            scale=scale,
            base_qty=base_qty,
            final_qty=qty,
        )

        return SizingResult(
            qty=round(qty, 6),
            approved=True,
            stop_distance=round(stop_distance, 4),
            risk_amount=round(risk_amount, 4),
        )

    def size(
        self,
        signal_confidence: float,
        atr: float,
        price: float,
        equity: float,
    ) -> float:
        if equity <= 0 or price <= 0:
            return 0.0

        atr = max(0.0, float(atr))
        stop_distance = atr if atr > 0 else price * 0.01
        stop_price = max(0.0, price - stop_distance)

        result = self.compute(
            equity=equity,
            entry_price=price,
            stop_price=stop_price,
            confidence=signal_confidence,
            atr=atr if atr > 0 else None,
        )
        return max(0.0, float(result.qty))

    def _confidence_scale(self, confidence: float) -> float:
        """
        Map confidence to a scale factor ∈ [min_scale, 1.0].
        """
        if confidence <= self._min_confidence:
            return self._min_scale
        if confidence >= 1.0:
            return 1.0
        span = 1.0 - self._min_confidence
        return self._min_scale + (confidence - self._min_confidence) / span * (
            1.0 - self._min_scale
        )

    @staticmethod
    def _reject(
        reason: str,
        stop_distance: float = 0.0,
        risk_amount: float = 0.0,
    ) -> SizingResult:
        logger.debug("position_sizer_rejected", reason=reason)
        return SizingResult(
            qty=0.0,
            approved=False,
            stop_distance=stop_distance,
            risk_amount=risk_amount,
            rejection_reason=reason,
        )