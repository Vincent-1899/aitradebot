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

    Args:
        risk_fraction:        Fraction of account equity to risk per trade.
        max_qty_per_trade:    Hard cap on shares/contracts per order.
        min_qty:              Minimum viable quantity; below this returns 0.
        max_notional_per_trade: Hard notional cap per order (in base currency).
        max_atr_stop_multiple: Reject if stop_distance > this × ATR.
                              Pass ``None`` to disable the ATR guard.
        min_confidence:       Confidence below which scaling hits its minimum.
        min_scale:            Minimum quantity scale factor at min_confidence.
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
    ) -> None:
        if not 0 < risk_fraction <= 0.25:
            raise ValueError(
                f"risk_fraction must be in (0, 0.25]; got {risk_fraction}."
            )
        self._risk_fraction = risk_fraction
        self._max_qty = max_qty_per_trade
        self._min_qty = min_qty
        self._max_notional = max_notional_per_trade
        self._max_atr_mult = max_atr_stop_multiple
        self._min_confidence = min_confidence
        self._min_scale = min_scale
        logger.info(
            "position_sizer_created",
            risk_fraction=risk_fraction,
            max_qty=max_qty_per_trade,
            max_notional=max_notional_per_trade,
            max_atr_stop_multiple=max_atr_stop_multiple,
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

        Args:
            equity:             Current account equity (base currency).
            entry_price:        Estimated entry price.
            stop_price:         Stop-loss price (strategy hint).
            confidence:         Signal confidence ∈ [0, 1].
            atr:                Current ATR value for the instrument.
                                Used for the stop-distance guard when provided.
            raw_qty_override:   If set, skip the base sizing calculation and
                                start from this quantity (still applies all
                                caps and guards).

        Returns:
            ``SizingResult``.
        """
        if equity <= 0:
            return self._reject("equity_nonpositive")
        if entry_price <= 0:
            return self._reject("entry_price_nonpositive")

        stop_distance = abs(entry_price - stop_price)
        if stop_distance <= 0:
            return self._reject("stop_distance_zero")

        # ATR guard: stop must not be wider than max_atr_stop_multiple × ATR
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

        # Confidence scaling: linear interpolation from min_scale to 1.0
        scale = self._confidence_scale(confidence)
        scaled_qty = base_qty * scale

        # Apply caps
        qty = min(scaled_qty, self._max_qty)
        if entry_price > 0:
            notional_cap_qty = self._max_notional / entry_price
            qty = min(qty, notional_cap_qty)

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

    def _confidence_scale(self, confidence: float) -> float:
        """
        Map confidence to a scale factor ∈ [min_scale, 1.0].

        Below ``min_confidence`` → ``min_scale``.
        At or above 1.0 → 1.0.
        Linear interpolation between.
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