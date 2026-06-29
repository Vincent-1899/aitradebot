"""
SlippageModel — practical slippage estimation for paper trading and backtesting.

Models provided
───────────────
1. ``SpreadSlippageModel``
   Estimates half-spread slippage from bid-ask spread (explicit or estimated
   from ATR).  The simplest realistic model for equities.

2. ``SquareRootImpactModel``
   Market impact using the square-root model:
       impact = eta × sigma × sqrt(qty / ADV) × entry_price
   Falls back to ``SpreadSlippageModel`` when ADV or vol is unavailable.

3. ``CompositeSlippageModel``
   Combines spread slippage and market impact additively.  All available
   kwargs are forwarded to both sub-models to ensure the spread model's
   ATR fallback activates correctly inside the composite.

4. ``FixedBpsSlippageModel``
   Deterministic basis-point slippage for sensitivity analysis.

All models implement ``SlippageModel`` (ABC):
    ``estimate(entry_price, qty, side, **kwargs) → SlippageEstimate``

Commission model
────────────────
``CommissionModel`` computes exchange + broker commission.
Default: Interactive Brokers tiered approximation ($0.005/share, min $1.00).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import structlog

from intraday_bot.core.events import Side

logger: structlog.BoundLogger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SlippageEstimate:
    """
    Result of a slippage calculation.

    Attributes:
        raw_price:       Input price before slippage.
        slippage_amount: Absolute price adjustment (always >= 0).
        adjusted_price:  Fill price after slippage (worse for the trader).
        slippage_bps:    Slippage in basis points relative to raw_price.
        model_name:      Name of the model that produced this estimate.
    """
    raw_price: float
    slippage_amount: float
    adjusted_price: float
    slippage_bps: float
    model_name: str


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------


class SlippageModel:
    """Simple slippage model used by unit tests and basic simulations."""

    def __init__(
        self,
        base_bps: float = 0.0,
        impact_coeff: float = 15.0,
        spread_scale: float = 50.0,
    ) -> None:
        self.base_bps = max(0.0, float(base_bps))
        self._impact_coeff = max(0.0, float(impact_coeff))
        self._spread_scale = max(0.0, float(spread_scale))

    def estimate_bps(
        self,
        qty: float,
        adv: float,
        spread: float,
    ) -> float:
        qty = max(0.0, float(qty))
        adv = max(0.0, float(adv))
        spread = max(0.0, float(spread))

        spread_bps = self._spread_scale * spread
        impact_bps = (
            0.0
            if qty <= 0.0 or adv <= 0.0
            else self._impact_coeff * math.sqrt(qty / adv)
        )
        return max(0.0, self.base_bps + spread_bps + impact_bps)

    def estimate(
        self,
        entry_price: float,
        qty: float,
        side: Side,
        spread: Optional[float] = None,
        atr: Optional[float] = None,
        adv: Optional[float] = None,
        daily_vol: Optional[float] = None,
    ) -> SlippageEstimate:
        bps = self.estimate_bps(
            qty=qty,
            adv=0.0 if adv is None else adv,
            spread=0.0 if spread is None else spread,
        )
        slippage_amount = entry_price * bps / 10_000.0 if entry_price > 0 else 0.0
        adjusted = self._adjust_price(entry_price, slippage_amount, side)
        return SlippageEstimate(
            raw_price=entry_price,
            slippage_amount=slippage_amount,
            adjusted_price=adjusted,
            slippage_bps=round(bps, 4),
            model_name="SlippageModel",
        )

    @staticmethod
    def _adjust_price(
        raw_price: float,
        slippage_amount: float,
        side: Side,
    ) -> float:
        """Apply slippage adversarially: buys fill higher, sells fill lower."""
        if side == Side.LONG:
            return raw_price + slippage_amount
        return raw_price - slippage_amount


# ---------------------------------------------------------------------------
# 1. SpreadSlippageModel
# ---------------------------------------------------------------------------


class SpreadSlippageModel(SlippageModel):
    """
    Half-spread slippage model.

    Slippage = (spread / 2) × (1 + spread_multiplier)

    Spread is sourced in priority order:
      1. Explicit ``spread`` argument.
      2. ``atr_spread_fraction × ATR`` estimate.
      3. ``price × fallback_bps / 10000`` baseline.

    Args:
        spread_multiplier:    Extra spread factor for adverse selection.
                              Default 0.0 = pure half-spread.
        atr_spread_fraction:  ATR fraction used as spread estimate.
                              Typical: 0.10–0.20.
        fallback_bps:         Basis-point fallback when no spread or ATR data.
    """

    def __init__(
        self,
        spread_multiplier: float = 0.0,
        atr_spread_fraction: float = 0.15,
        fallback_bps: float = 5.0,
    ) -> None:
        self._spread_mult = spread_multiplier
        self._atr_frac = atr_spread_fraction
        self._fallback_bps = fallback_bps

    def estimate(
        self,
        entry_price: float,
        qty: float,
        side: Side,
        spread: Optional[float] = None,
        atr: Optional[float] = None,
        adv: Optional[float] = None,
        daily_vol: Optional[float] = None,
    ) -> SlippageEstimate:
        if spread is not None and spread > 0:
            effective_spread = spread
        elif atr is not None and atr > 0:
            effective_spread = atr * self._atr_frac
        else:
            effective_spread = entry_price * self._fallback_bps / 10_000.0

        slippage = (effective_spread / 2.0) * (1.0 + self._spread_mult)
        adjusted = self._adjust_price(entry_price, slippage, side)
        bps = (slippage / entry_price) * 10_000.0 if entry_price > 0 else 0.0

        return SlippageEstimate(
            raw_price=entry_price,
            slippage_amount=slippage,
            adjusted_price=adjusted,
            slippage_bps=round(bps, 4),
            model_name="SpreadSlippageModel",
        )


# ---------------------------------------------------------------------------
# 2. SquareRootImpactModel
# ---------------------------------------------------------------------------


class SquareRootImpactModel(SlippageModel):
    """
    Square-root market impact model.

    impact = eta × sigma × sqrt(qty / ADV) × entry_price

    where:
      eta       = market impact coefficient (literature range 0.1–0.5)
      sigma     = daily return vol (e.g. 0.02 for 2% daily vol)
      qty / ADV = participation rate

    Falls back to ``SpreadSlippageModel`` when ADV or daily_vol is None,
    forwarding all available kwargs so the spread/ATR fallback activates.

    Args:
        eta:           Market impact coefficient.
        fallback_model: Used when ADV/vol data is unavailable.
    """

    def __init__(
        self,
        eta: float = 0.25,
        fallback_model: Optional[SlippageModel] = None,
    ) -> None:
        if not 0 < eta <= 2.0:
            raise ValueError(f"eta must be in (0, 2.0]; got {eta}")
        self._eta = eta
        self._fallback = fallback_model or SpreadSlippageModel()

    def estimate(
        self,
        entry_price: float,
        qty: float,
        side: Side,
        spread: Optional[float] = None,
        atr: Optional[float] = None,
        adv: Optional[float] = None,
        daily_vol: Optional[float] = None,
    ) -> SlippageEstimate:
        if adv is None or daily_vol is None or adv <= 0 or daily_vol <= 0:
            return self._fallback.estimate(
                entry_price, qty, side,
                spread=spread, atr=atr, adv=adv, daily_vol=daily_vol,
            )

        participation = qty / adv
        impact_price = self._eta * daily_vol * math.sqrt(participation) * entry_price
        adjusted = self._adjust_price(entry_price, impact_price, side)
        bps = (impact_price / entry_price) * 10_000.0 if entry_price > 0 else 0.0

        return SlippageEstimate(
            raw_price=entry_price,
            slippage_amount=impact_price,
            adjusted_price=adjusted,
            slippage_bps=round(bps, 4),
            model_name="SquareRootImpactModel",
        )


# ---------------------------------------------------------------------------
# 3. CompositeSlippageModel
# ---------------------------------------------------------------------------


class CompositeSlippageModel(SlippageModel):
    """
    Combines spread slippage and market impact additively.

    Total slippage = spread_slippage + impact_weight × market_impact

    All available kwargs (spread, atr, adv, daily_vol) are forwarded to
    both sub-models, ensuring:
      - The spread model uses explicit spread or ATR as intended.
      - The impact model's fallback (SpreadSlippageModel) also benefits
        from spread/ATR data when ADV/vol is unavailable.

    Args:
        spread_model:  ``SpreadSlippageModel`` instance.
        impact_model:  ``SquareRootImpactModel`` instance.
        impact_weight: Scale factor for the market impact component.
                       Default 1.0.  Set < 1.0 to dampen impact.
    """

    def __init__(
        self,
        spread_model: Optional[SpreadSlippageModel] = None,
        impact_model: Optional[SquareRootImpactModel] = None,
        impact_weight: float = 1.0,
    ) -> None:
        self._spread = spread_model or SpreadSlippageModel()
        self._impact = impact_model or SquareRootImpactModel()
        self._impact_weight = impact_weight

    def estimate(
        self,
        entry_price: float,
        qty: float,
        side: Side,
        spread: Optional[float] = None,
        atr: Optional[float] = None,
        adv: Optional[float] = None,
        daily_vol: Optional[float] = None,
    ) -> SlippageEstimate:
        s = self._spread.estimate(
            entry_price, qty, side,
            spread=spread, atr=atr, adv=adv, daily_vol=daily_vol,
        )
        i = self._impact.estimate(
            entry_price, qty, side,
            spread=spread, atr=atr, adv=adv, daily_vol=daily_vol,
        )
        total_slippage = s.slippage_amount + self._impact_weight * i.slippage_amount
        adjusted = self._adjust_price(entry_price, total_slippage, side)
        bps = (total_slippage / entry_price) * 10_000.0 if entry_price > 0 else 0.0

        return SlippageEstimate(
            raw_price=entry_price,
            slippage_amount=total_slippage,
            adjusted_price=adjusted,
            slippage_bps=round(bps, 4),
            model_name="CompositeSlippageModel",
        )


# ---------------------------------------------------------------------------
# 4. FixedBpsSlippageModel
# ---------------------------------------------------------------------------


class FixedBpsSlippageModel(SlippageModel):
    """
    Deterministic fixed-basis-point slippage model.

    Useful for sensitivity analysis and when spread/ADV data is unavailable.

    Args:
        bps: Basis points of slippage per trade (default: 5 bps).
    """

    def __init__(self, bps: float = 5.0) -> None:
        self._bps = bps

    def estimate(
        self,
        entry_price: float,
        qty: float,
        side: Side,
        spread: Optional[float] = None,
        atr: Optional[float] = None,
        adv: Optional[float] = None,
        daily_vol: Optional[float] = None,
    ) -> SlippageEstimate:
        slippage = entry_price * self._bps / 10_000.0
        adjusted = self._adjust_price(entry_price, slippage, side)
        return SlippageEstimate(
            raw_price=entry_price,
            slippage_amount=slippage,
            adjusted_price=adjusted,
            slippage_bps=self._bps,
            model_name=f"FixedBpsSlippageModel({self._bps}bps)",
        )


# ---------------------------------------------------------------------------
# CommissionModel
# ---------------------------------------------------------------------------


@dataclass
class CommissionModel:
    """
    Commission calculator.

    Supports per-share commission with minimum per-trade floor and a
    notional percentage cap (prevents over-commission on penny stocks).

    Default: IBKR tiered approximation ($0.005/share, min $1.00/trade).

    Args:
        per_share:          Commission per share/contract.
        per_trade:          Minimum commission per trade.
        max_pct_of_trade:   Cap commission as fraction of trade notional.
                            Default 0.02 (2%).
    """
    per_share: float = 0.005
    per_trade: float = 1.00
    max_pct_of_trade: float = 0.02

    def compute(self, qty: float, fill_price: float) -> float:
        """
        Compute commission for a fill.

        Args:
            qty:        Fill quantity (shares/contracts).
            fill_price: Execution price.

        Returns:
            Commission amount in base currency, rounded to 4 decimal places.
        """
        raw = max(abs(qty) * self.per_share, self.per_trade)
        notional = abs(qty) * fill_price
        cap = notional * self.max_pct_of_trade if notional > 0 else raw
        return round(min(raw, cap), 4)