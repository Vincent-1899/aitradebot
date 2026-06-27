"""
SentimentThresholdGate — pre-trade sentiment veto gate.

A synchronous, read-only gate (reads from ``SentimentAggregator``) that
evaluates whether the current sentiment state for a symbol permits a
proposed trade in a given direction.

Gate decisions:

  APPROVE   — sentiment is neutral, supportive, or data is unreliable.
  DOWNGRADE — sentiment weakly opposes the trade; allowed but should prompt
              reduced position size.
  VETO      — sentiment strongly opposes the trade with high confidence;
              the order must be blocked.

Decision logic:
  1. Fetch ``(aggregate_score, confidence, is_reliable)`` from the aggregator.
  2. If not reliable → APPROVE (insufficient data; gate is transparent).
  3. If ``aggregate_conf < min_confidence`` → APPROVE (unreliable aggregate).
  4. Compute directional alignment:
       direction_sign  = +1 for LONG, -1 for SHORT
       aligned_score   = aggregate_score × direction_sign
       opposition      = max(0, -aligned_score) × aggregate_conf
     ``opposition`` ∈ [0, 1]: 0 = fully aligned, 1 = maximally opposed.
     Note: by the time we compute ``opposition``, ``aggregate_conf >=
     min_confidence`` is guaranteed by check 3 above.
  5. Thresholds:
       opposition >= veto_threshold      → VETO
       opposition >= downgrade_threshold → DOWNGRADE
       else                              → APPROVE

Per-strategy sensitivity:
  Momentum strategies should use tight veto thresholds (align with news).
  Mean-reversion strategies should disable the gate entirely — they
  intentionally fade sentiment-driven moves.
  Configure via ``configure_strategy(strategy_id, StrategyGateConfig(...))``
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

import structlog

from intraday_bot.core.events import Side
from intraday_bot.sentiment.aggregator import SentimentAggregator

logger: structlog.BoundLogger = structlog.get_logger(__name__)

_DEFAULT_VETO_THRESHOLD: float = 0.35
_DEFAULT_DOWNGRADE_THRESHOLD: float = 0.15
_DEFAULT_MAX_AGE_SECONDS: float = 900.0
_DEFAULT_MIN_CONFIDENCE: float = 0.35


# ---------------------------------------------------------------------------
# Gate outcome types
# ---------------------------------------------------------------------------


class GateOutcome(str, Enum):
    """
    Outcome of a sentiment gate evaluation.

    APPROVE   — Trade is cleared by the sentiment gate.
    DOWNGRADE — Trade is permitted but sentiment suggests reduced sizing.
    VETO      — Trade is blocked by the sentiment gate.
    """
    APPROVE = "APPROVE"
    DOWNGRADE = "DOWNGRADE"
    VETO = "VETO"


@dataclass(frozen=True)
class GateDecision:
    """
    Immutable result of a sentiment gate evaluation.

    Attributes:
        symbol:          Normalised ticker symbol.
        side:            Proposed trade direction.
        outcome:         Gate decision.
        opposition:      Confidence-weighted opposition score ∈ [0, 1].
        aggregate_score: Raw sentiment aggregate at evaluation time.
        aggregate_conf:  Sentiment confidence at evaluation time.
        is_reliable:     Whether the sentiment data was considered reliable.
        reason:          Human-readable explanation of the decision.
        strategy_id:     Originating strategy identifier (if provided).
    """
    symbol: str
    side: Side
    outcome: GateOutcome
    opposition: float
    aggregate_score: float
    aggregate_conf: float
    is_reliable: bool
    reason: str
    strategy_id: Optional[str] = None


# ---------------------------------------------------------------------------
# Per-strategy threshold configuration
# ---------------------------------------------------------------------------


@dataclass
class StrategyGateConfig:
    """
    Per-strategy threshold overrides for the sentiment gate.

    Unset fields inherit the gate's global defaults.

    Attributes:
        veto_threshold:      Opposition score above which trades are vetoed.
        downgrade_threshold: Opposition score above which trades are downgraded.
        max_age_seconds:     Maximum sentiment age in seconds.
        min_confidence:      Minimum aggregate confidence for gate to activate.
        enabled:             ``False`` → gate always returns APPROVE for this
                             strategy (e.g. mean-reversion strategies).
    """
    veto_threshold: Optional[float] = None
    downgrade_threshold: Optional[float] = None
    max_age_seconds: Optional[float] = None
    min_confidence: Optional[float] = None
    enabled: bool = True


# ---------------------------------------------------------------------------
# SentimentThresholdGate
# ---------------------------------------------------------------------------


class SentimentThresholdGate:
    """
    Synchronous pre-trade sentiment veto gate.

    Reads from ``SentimentAggregator`` and returns a ``GateDecision``
    indicating whether a proposed trade should be approved, downgraded,
    or vetoed.

    Designed to be called synchronously from the ``PreTradeRiskGate``
    (Phase 6) in the order submission path.

    Args:
        aggregator:           Shared ``SentimentAggregator``.
        veto_threshold:       Default opposition threshold for VETO.
        downgrade_threshold:  Default opposition threshold for DOWNGRADE.
        max_age_seconds:      Default max sentiment age before data is stale.
        min_confidence:       Default minimum aggregate confidence for gate
                              to activate.
    """

    def __init__(
        self,
        aggregator: SentimentAggregator,
        veto_threshold: float = _DEFAULT_VETO_THRESHOLD,
        downgrade_threshold: float = _DEFAULT_DOWNGRADE_THRESHOLD,
        max_age_seconds: float = _DEFAULT_MAX_AGE_SECONDS,
        min_confidence: float = _DEFAULT_MIN_CONFIDENCE,
    ) -> None:
        if downgrade_threshold >= veto_threshold:
            raise ValueError(
                f"downgrade_threshold ({downgrade_threshold}) must be strictly "
                f"less than veto_threshold ({veto_threshold})."
            )
        self._aggregator = aggregator
        self._default_veto = veto_threshold
        self._default_downgrade = downgrade_threshold
        self._default_max_age = max_age_seconds
        self._default_min_conf = min_confidence
        self._strategy_configs: dict[str, StrategyGateConfig] = {}
        logger.info(
            "sentiment_threshold_gate_created",
            veto_threshold=veto_threshold,
            downgrade_threshold=downgrade_threshold,
            max_age_seconds=max_age_seconds,
        )

    # ------------------------------------------------------------------
    # Strategy configuration
    # ------------------------------------------------------------------

    def configure_strategy(
        self,
        strategy_id: str,
        config: StrategyGateConfig,
    ) -> None:
        """
        Register per-strategy threshold overrides.

        Args:
            strategy_id: Unique strategy identifier.
            config:      ``StrategyGateConfig`` with override values.
        """
        self._strategy_configs[strategy_id] = config
        logger.info(
            "sentiment_gate_strategy_configured",
            strategy_id=strategy_id,
            enabled=config.enabled,
            veto=config.veto_threshold,
            downgrade=config.downgrade_threshold,
        )

    # ------------------------------------------------------------------
    # Primary gate evaluation
    # ------------------------------------------------------------------

    def evaluate(
        self,
        symbol: str,
        side: Side,
        strategy_id: Optional[str] = None,
    ) -> GateDecision:
        """
        Evaluate whether the proposed trade passes the sentiment gate.

        Args:
            symbol:      Normalised ticker symbol.
            side:        Proposed trade direction.
            strategy_id: Optional strategy identifier for per-strategy overrides.

        Returns:
            ``GateDecision`` with outcome, opposition score, and reason.
        """
        cfg = self._strategy_configs.get(strategy_id) if strategy_id else None

        # Gate disabled for this strategy
        if cfg is not None and not cfg.enabled:
            return GateDecision(
                symbol=symbol,
                side=side,
                outcome=GateOutcome.APPROVE,
                opposition=0.0,
                aggregate_score=0.0,
                aggregate_conf=0.0,
                is_reliable=False,
                reason="gate_disabled_for_strategy",
                strategy_id=strategy_id,
            )

        # Resolve effective thresholds
        veto_thr = (
            cfg.veto_threshold
            if (cfg and cfg.veto_threshold is not None)
            else self._default_veto
        )
        downgrade_thr = (
            cfg.downgrade_threshold
            if (cfg and cfg.downgrade_threshold is not None)
            else self._default_downgrade
        )
        max_age = (
            cfg.max_age_seconds
            if (cfg and cfg.max_age_seconds is not None)
            else self._default_max_age
        )
        min_conf = (
            cfg.min_confidence
            if (cfg and cfg.min_confidence is not None)
            else self._default_min_conf
        )

        # Fetch current sentiment
        agg_score, agg_conf, is_reliable = self._aggregator.get_score(
            symbol, max_age_seconds=max_age
        )

        # Insufficient data — do not block
        if not is_reliable:
            return GateDecision(
                symbol=symbol,
                side=side,
                outcome=GateOutcome.APPROVE,
                opposition=0.0,
                aggregate_score=agg_score,
                aggregate_conf=agg_conf,
                is_reliable=False,
                reason="insufficient_sentiment_data",
                strategy_id=strategy_id,
            )

        # Confidence below minimum — gate does not activate
        if agg_conf < min_conf:
            return GateDecision(
                symbol=symbol,
                side=side,
                outcome=GateOutcome.APPROVE,
                opposition=0.0,
                aggregate_score=agg_score,
                aggregate_conf=agg_conf,
                is_reliable=True,
                reason="sentiment_confidence_below_threshold",
                strategy_id=strategy_id,
            )

        # Directional alignment
        direction_sign = 1.0 if side == Side.LONG else -1.0
        aligned_score = agg_score * direction_sign
        # Opposition: how strongly sentiment opposes the trade, confidence-weighted.
        # agg_conf >= min_conf is guaranteed at this point.
        opposition = round(max(0.0, min(-aligned_score * agg_conf, 1.0)), 4)

        if opposition >= veto_thr:
            outcome = GateOutcome.VETO
            reason = (
                f"sentiment_veto: opposition={opposition:.3f} "
                f">= veto_threshold={veto_thr:.3f}, "
                f"score={agg_score:.3f}, conf={agg_conf:.3f}"
            )
            logger.info(
                "sentiment_gate_veto",
                symbol=symbol,
                side=side.value,
                opposition=opposition,
                agg_score=agg_score,
                strategy_id=strategy_id,
            )
        elif opposition >= downgrade_thr:
            outcome = GateOutcome.DOWNGRADE
            reason = (
                f"sentiment_downgrade: opposition={opposition:.3f} "
                f">= downgrade_threshold={downgrade_thr:.3f}, "
                f"score={agg_score:.3f}, conf={agg_conf:.3f}"
            )
            logger.debug(
                "sentiment_gate_downgrade",
                symbol=symbol,
                side=side.value,
                opposition=opposition,
                agg_score=agg_score,
                strategy_id=strategy_id,
            )
        else:
            outcome = GateOutcome.APPROVE
            reason = (
                f"sentiment_approve: opposition={opposition:.3f} "
                f"< downgrade_threshold={downgrade_thr:.3f}"
            )

        return GateDecision(
            symbol=symbol,
            side=side,
            outcome=outcome,
            opposition=opposition,
            aggregate_score=agg_score,
            aggregate_conf=agg_conf,
            is_reliable=True,
            reason=reason,
            strategy_id=strategy_id,
        )

    # ------------------------------------------------------------------
    # Batch evaluation
    # ------------------------------------------------------------------

    def evaluate_batch(
        self,
        requests: list[tuple[str, Side]],
        strategy_id: Optional[str] = None,
    ) -> dict[str, GateDecision]:
        """
        Evaluate the gate for multiple ``(symbol, side)`` pairs at once.

        Args:
            requests:    List of ``(symbol, side)`` tuples.  Each symbol must
                         appear at most once.
            strategy_id: Optional strategy identifier applied to all requests.

        Returns:
            Dict mapping symbol → ``GateDecision``.

        Raises:
            ValueError: If the same symbol appears more than once in
                        *requests*, as the second result would silently
                        overwrite the first.
        """
        seen: set[str] = set()
        for symbol, _ in requests:
            if symbol in seen:
                raise ValueError(
                    f"Duplicate symbol '{symbol}' in evaluate_batch requests. "
                    "Submit each symbol at most once per batch."
                )
            seen.add(symbol)

        return {
            symbol: self.evaluate(symbol, side, strategy_id)
            for symbol, side in requests
        }

    # ------------------------------------------------------------------
    # Convenience helpers
    # ------------------------------------------------------------------

    def is_vetoed(
        self,
        symbol: str,
        side: Side,
        strategy_id: Optional[str] = None,
    ) -> bool:
        """
        Return ``True`` if the gate would veto this trade.

        Equivalent to ``evaluate(...).outcome == GateOutcome.VETO``.
        """
        return self.evaluate(symbol, side, strategy_id).outcome == GateOutcome.VETO

    def summary(self) -> dict[str, object]:
        """Return a summary of current configuration for dashboard reporting."""
        return {
            "default_veto_threshold": self._default_veto,
            "default_downgrade_threshold": self._default_downgrade,
            "default_max_age_seconds": self._default_max_age,
            "default_min_confidence": self._default_min_conf,
            "strategy_overrides": {
                sid: {
                    "enabled": cfg.enabled,
                    "veto": cfg.veto_threshold,
                    "downgrade": cfg.downgrade_threshold,
                }
                for sid, cfg in self._strategy_configs.items()
            },
        }