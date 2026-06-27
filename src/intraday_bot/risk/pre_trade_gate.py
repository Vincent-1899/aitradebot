"""
PreTradeGate — composite pre-trade risk gate.

Combines all Phase 8 risk checks into a single synchronous validation
flow for each candidate ``OrderRequest`` from the strategy layer.

Approval flow (in order)
────────────────────────
For ENTER intents:
  1. SessionGuard.can_enter()            — session open + no-entry window
  2. DrawdownBreaker.is_halted()         — daily loss / drawdown / consec losses
  3. entry price resolution              — via injected ``get_entry_price``
  4. PositionSizer.compute()             — risk-fraction sizing + confidence scale
  5. PortfolioRiskManager.check_enter()  — notional + symbol + group caps
  6. SentimentFilter (inline, optional)  — veto if sentiment opposes direction

For EXIT / SCALE / REDUCE intents:
  - Only ``SessionGuard.is_session_open()`` is checked.
  - Sizing is skipped.
  - DrawdownBreaker and portfolio caps do NOT block exits or reduces.
  - EXIT orders are passed through even when the session is closed
    (emergency liquidation).

Output
──────
``evaluate()`` returns an ``ApprovedOrder`` when approved, ``None`` when
rejected.

``ApprovedOrder.final_qty`` semantics:
  - ENTER: risk-approved quantity from ``PositionSizer``.
  - EXIT:  ``request.raw_qty`` if provided; ``None`` if not — meaning
           "close the full open position".  The Phase 9 execution layer
           interprets ``final_qty=None`` as "full close".
  - SCALE / REDUCE: ``request.raw_qty`` if provided, otherwise ``None``.

``Topic.RISK_EVENT`` dependency:
  ``DrawdownBreaker`` publishes on ``Topic.RISK_EVENT`` (not
  ``Topic.ORDER_SUBMITTED``).  The ``src/core/events.py`` ``Topic`` enum
  must include ``RISK_EVENT``.  If it does not, add it in the Phase 8→9
  migration patch.

Thread safety
─────────────
``evaluate()`` is designed for single-threaded consumption (the Phase 9
risk loop).  Individual components are themselves thread-safe.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable, Optional

import structlog

from intraday_bot.core.events import Side
from intraday_bot.risk.drawdown_breaker import DrawdownBreaker
from intraday_bot.risk.portfolio_risk_manager import PortfolioRiskManager
from intraday_bot.risk.position_sizer import PositionSizer, SizingResult
from intraday_bot.risk.session_guard import SessionGuard
from intraday_bot.strategies.base_strategy import OrderRequest, TradeIntent

if TYPE_CHECKING:
    from intraday_bot.sentiment.aggregator import SentimentAggregator

logger: structlog.BoundLogger = structlog.get_logger(__name__)

_DEFAULT_SENTIMENT_VETO_THRESHOLD: float = 0.45
_DEFAULT_SENTIMENT_MAX_AGE: float = 900.0

# Sentinel constant: when an EXIT's final_qty is None, Phase 9 closes the
# full open position.  Defined here for documentation clarity; Phase 9
# checks ``approved.final_qty is None``.
CLOSE_FULL_POSITION: None = None


# ---------------------------------------------------------------------------
# ApprovedOrder — execution layer contract
# ---------------------------------------------------------------------------


@dataclass
class ApprovedOrder:
    """
    A risk-approved order ready for Phase 9 execution.

    This is the clean boundary object between Phase 8 and Phase 9.
    The ``OrderRouter`` reads ``final_qty``, ``final_stop``, ``side``,
    ``symbol``, and ``intent`` to construct broker-specific payloads.

    Attributes:
        request:        Original ``OrderRequest`` from the strategy.
        final_qty:      Risk-approved quantity.
                        ``None`` for EXIT/REDUCE when the full position
                        should be closed — Phase 9 resolves this from
                        ``PortfolioRiskManager.get_position(symbol).qty``.
        final_stop:     Risk-approved stop-loss price hint.
        gate_notes:     Pipe-delimited audit trail of gate decisions.
        approved_at:    Unix timestamp of gate approval.
        sizing_result:  ``SizingResult`` from ``PositionSizer`` (ENTER only).
                        ``None`` for EXIT/SCALE/REDUCE.
    """
    request: OrderRequest
    final_qty: Optional[float]
    final_stop: Optional[float]
    gate_notes: str
    approved_at: float = field(default_factory=time.time)
    sizing_result: Optional[SizingResult] = None

    @property
    def symbol(self) -> str:
        return self.request.symbol

    @property
    def side(self) -> Side:
        return self.request.side

    @property
    def intent(self) -> TradeIntent:
        return self.request.intent

    @property
    def strategy_id(self) -> str:
        return self.request.strategy_id

    @property
    def is_full_close(self) -> bool:
        """
        ``True`` when this is an EXIT/REDUCE with no explicit quantity,
        indicating the execution layer should close the entire open position.
        """
        return self.final_qty is None and self.intent in (
            TradeIntent.EXIT,
            TradeIntent.REDUCE,
        )


# ---------------------------------------------------------------------------
# RejectionRecord — lightweight audit object
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RejectionRecord:
    """
    Immutable record of a gate rejection for audit and reporting.

    Attributes:
        strategy_id:  Strategy that submitted the request.
        symbol:       Ticker.
        intent:       Trade intent string.
        reason:       Pipe-delimited rejection reason chain.
        rejected_at:  Unix timestamp.
    """
    strategy_id: str
    symbol: str
    intent: str
    reason: str
    rejected_at: float = field(default_factory=time.time)


# ---------------------------------------------------------------------------
# PreTradeGate
# ---------------------------------------------------------------------------


class PreTradeGate:
    """
    Composite pre-trade risk gate.

    Args:
        session_guard:            Phase 8 ``SessionGuard``.
        drawdown_breaker:         Phase 8 ``DrawdownBreaker``.
        portfolio_manager:        Phase 8 ``PortfolioRiskManager``.
        position_sizer:           Phase 8 ``PositionSizer``.
        get_equity:               Callable ``() → float`` returning current
                                  account equity.  In live trading: broker
                                  API call.  In backtesting: fixed or
                                  simulated value.
        get_entry_price:          Callable ``(symbol: str) → float`` returning
                                  the estimated entry price (mid or last trade).
        sentiment_aggregator:     Optional ``SentimentAggregator``.  When
                                  ``None``, the sentiment filter is disabled.
        sentiment_veto_threshold: Magnitude of ``score × confidence`` product
                                  above which a trade is vetoed.
        sentiment_max_age:        Max age (seconds) for reliable sentiment.
    """

    def __init__(
        self,
        session_guard: SessionGuard,
        drawdown_breaker: DrawdownBreaker,
        portfolio_manager: PortfolioRiskManager,
        position_sizer: PositionSizer,
        get_equity: Callable[[], float],
        get_entry_price: Callable[[str], float],
        sentiment_aggregator: Optional["SentimentAggregator"] = None,
        sentiment_veto_threshold: float = _DEFAULT_SENTIMENT_VETO_THRESHOLD,
        sentiment_max_age: float = _DEFAULT_SENTIMENT_MAX_AGE,
    ) -> None:
        self._session = session_guard
        self._drawdown = drawdown_breaker
        self._portfolio = portfolio_manager
        self._sizer = position_sizer
        self._get_equity: Callable[[], float] = get_equity
        self._get_entry_price: Callable[[str], float] = get_entry_price
        self._sentiment: Optional["SentimentAggregator"] = sentiment_aggregator
        self._sentiment_veto = sentiment_veto_threshold
        self._sentiment_max_age = sentiment_max_age
        self._rejection_log: list[RejectionRecord] = []
        logger.info(
            "pre_trade_gate_created",
            sentiment_enabled=sentiment_aggregator is not None,
            sentiment_veto_threshold=sentiment_veto_threshold,
        )

    # ------------------------------------------------------------------
    # Primary evaluation interface
    # ------------------------------------------------------------------

    def evaluate(
        self,
        request: OrderRequest,
    ) -> Optional[ApprovedOrder]:
        """
        Evaluate a single ``OrderRequest`` through all risk gates.

        Returns an ``ApprovedOrder`` if approved, ``None`` if rejected.
        All rejections are appended to ``self._rejection_log``.

        Args:
            request: ``OrderRequest`` from ``SignalAggregator.drain()``.

        Returns:
            ``ApprovedOrder`` or ``None``.
        """
        if request.intent == TradeIntent.ENTER:
            return self._evaluate_enter(request)
        return self._evaluate_non_enter(request)

    def evaluate_batch(
        self,
        requests: list[OrderRequest],
    ) -> list[ApprovedOrder]:
        """
        Evaluate a list of ``OrderRequest`` objects in FIFO order.

        Returns only approved orders.

        Fast-path: if the drawdown breaker is halted at the start of the
        batch, all ENTER intents are rejected immediately without individual
        evaluation — reducing log noise.
        """
        approved: list[ApprovedOrder] = []

        # Fast-path rejection for ENTER orders when breaker is halted
        halted, halt_reason = self._drawdown.is_halted()
        if halted:
            for req in requests:
                if req.intent == TradeIntent.ENTER:
                    self._record_rejection(
                        req,
                        reason=f"drawdown_breaker_halted_batch|{halt_reason}",
                        notes=["intent=ENTER", "batch_fast_path=true"],
                    )
                else:
                    result = self._evaluate_non_enter(req)
                    if result is not None:
                        approved.append(result)
            return approved

        for req in requests:
            result = self.evaluate(req)
            if result is not None:
                approved.append(result)
        return approved

    # ------------------------------------------------------------------
    # Query / reporting
    # ------------------------------------------------------------------

    def rejection_log(self) -> list[RejectionRecord]:
        """Return a copy of all rejection records this session."""
        return list(self._rejection_log)

    def reset(self) -> None:
        """Clear the rejection log.  Call at session start."""
        self._rejection_log.clear()
        logger.info("pre_trade_gate_reset")

    # ------------------------------------------------------------------
    # Internal — ENTER flow
    # ------------------------------------------------------------------

    def _evaluate_enter(
        self,
        request: OrderRequest,
    ) -> Optional[ApprovedOrder]:
        notes: list[str] = ["intent=ENTER"]

        # 1. Session guard
        if not self._session.can_enter():
            return self._record_rejection(
                request,
                reason="session_guard_blocked",
                notes=notes,
            )
        notes.append("session=ok")

        # 2. Drawdown breaker
        halted, halt_reason = self._drawdown.is_halted()
        if halted:
            return self._record_rejection(
                request,
                reason=f"drawdown_breaker_halted|{halt_reason}",
                notes=notes,
            )
        notes.append("drawdown=ok")

        # 3. Entry price resolution
        try:
            entry_price = float(self._get_entry_price(request.symbol))
        except Exception as exc:
            return self._record_rejection(
                request,
                reason=f"entry_price_fetch_failed|{exc}",
                notes=notes,
            )
        if entry_price <= 0:
            return self._record_rejection(
                request,
                reason=f"entry_price_nonpositive|price={entry_price}",
                notes=notes,
            )

        # 4. Stop price — use strategy hint or fall back to ATR-based default
        if request.stop_price is not None:
            stop_price = request.stop_price
        else:
            # 1.5% fallback stop — log a warning so strategies are alerted
            default_pct = 0.985 if request.side == Side.LONG else 1.015
            stop_price = entry_price * default_pct
            logger.warning(
                "pre_trade_gate_using_fallback_stop",
                symbol=request.symbol,
                strategy_id=request.strategy_id,
                entry_price=entry_price,
                fallback_stop=stop_price,
                message=(
                    "OrderRequest.stop_price was None. "
                    "Using 1.5% default stop. "
                    "Strategies should always set stop_price from ATR."
                ),
            )

        # 5. Equity fetch
        try:
            equity = float(self._get_equity())
        except Exception as exc:
            return self._record_rejection(
                request,
                reason=f"equity_fetch_failed|{exc}",
                notes=notes,
            )

        # 6. Position sizing
        sizing = self._sizer.compute(
            equity=equity,
            entry_price=entry_price,
            stop_price=stop_price,
            confidence=request.signal_score,
            raw_qty_override=request.raw_qty,
        )
        if not sizing.approved:
            return self._record_rejection(
                request,
                reason=f"sizer_rejected|{sizing.rejection_reason}",
                notes=notes,
            )
        notes.append(
            f"sizer=ok|qty={sizing.qty:.4f}|"
            f"stop_dist={sizing.stop_distance:.4f}|"
            f"risk_amt={sizing.risk_amount:.2f}"
        )

        # 7. Portfolio exposure checks
        allowed, port_reason = self._portfolio.check_enter(
            symbol=request.symbol,
            side=request.side,
            qty=sizing.qty,
            entry_price=entry_price,
        )
        if not allowed:
            return self._record_rejection(
                request,
                reason=f"portfolio_rejected|{port_reason}",
                notes=notes,
            )
        notes.append("portfolio=ok")

        # 8. Sentiment filter (optional, inline)
        if self._sentiment is not None:
            veto_reason = self._check_sentiment(request.symbol, request.side)
            if veto_reason is not None:
                return self._record_rejection(
                    request,
                    reason=f"sentiment_veto|{veto_reason}",
                    notes=notes,
                )
        notes.append("sentiment=ok")

        gate_notes = "|".join(notes)
        logger.info(
            "pre_trade_gate_approved",
            strategy_id=request.strategy_id,
            symbol=request.symbol,
            side=request.side.value,
            final_qty=sizing.qty,
            final_stop=stop_price,
            gate_notes=gate_notes,
        )

        return ApprovedOrder(
            request=request,
            final_qty=sizing.qty,
            final_stop=stop_price,
            gate_notes=gate_notes,
            sizing_result=sizing,
        )

    # ------------------------------------------------------------------
    # Internal — non-ENTER flow
    # ------------------------------------------------------------------

    def _evaluate_non_enter(
        self,
        request: OrderRequest,
    ) -> Optional[ApprovedOrder]:
        """
        For EXIT, SCALE, REDUCE: only check session open.

        EXIT orders are passed through even when the session is technically
        closed (emergency liquidation path).

        ``final_qty`` is:
          - ``request.raw_qty`` when explicitly set by the strategy.
          - ``None`` when not set — the execution layer interprets this as
            "close the full open position" (checked via ``is_full_close``).
        """
        notes: list[str] = [f"intent={request.intent.value}"]

        session_open = self._session.is_session_open()

        if not session_open:
            if request.intent == TradeIntent.EXIT:
                # Allow EXIT outside session hours for emergency liquidation
                notes.append("session=closed_exit_allowed")
                logger.warning(
                    "pre_trade_gate_exit_outside_session",
                    symbol=request.symbol,
                    strategy_id=request.strategy_id,
                )
            else:
                # SCALE and REDUCE blocked outside session hours
                return self._record_rejection(
                    request,
                    reason="session_closed_non_exit_blocked",
                    notes=notes,
                )
        else:
            notes.append("session=ok")

        # final_qty: None means "close full position" (Phase 9 resolves from
        # PortfolioRiskManager.get_position(symbol).qty)
        final_qty: Optional[float] = request.raw_qty  # may be None

        gate_notes = "|".join(notes)
        logger.info(
            "pre_trade_gate_approved_non_enter",
            strategy_id=request.strategy_id,
            symbol=request.symbol,
            intent=request.intent.value,
            final_qty=final_qty,
            is_full_close=final_qty is None,
            gate_notes=gate_notes,
        )

        return ApprovedOrder(
            request=request,
            final_qty=final_qty,
            final_stop=request.stop_price,
            gate_notes=gate_notes,
            sizing_result=None,
        )

    # ------------------------------------------------------------------
    # Internal — sentiment check
    # ------------------------------------------------------------------

    def _check_sentiment(
        self,
        symbol: str,
        side: Side,
    ) -> Optional[str]:
        """
        Return a veto reason string if sentiment strongly opposes *side*.

        Returns ``None`` if no veto (including on sentiment errors —
        errors are treated as no-signal, not as a block).
        """
        try:
            score, conf, reliable = self._sentiment.get_score(
                symbol,
                max_age_seconds=self._sentiment_max_age,
            )
        except Exception as exc:
            logger.warning(
                "pre_trade_gate_sentiment_error",
                symbol=symbol,
                error=str(exc),
            )
            return None  # Non-blocking: sentiment errors do not veto trades

        if not reliable:
            return None

        sentiment_signal = score * conf

        if side == Side.LONG and sentiment_signal < -self._sentiment_veto:
            return (
                f"bearish_sentiment_vetoes_long|"
                f"score={score:.3f}|conf={conf:.3f}|signal={sentiment_signal:.3f}"
            )
        if side == Side.SHORT and sentiment_signal > self._sentiment_veto:
            return (
                f"bullish_sentiment_vetoes_short|"
                f"score={score:.3f}|conf={conf:.3f}|signal={sentiment_signal:.3f}"
            )
        return None

    # ------------------------------------------------------------------
    # Internal — rejection handler
    # ------------------------------------------------------------------

    def _record_rejection(
        self,
        request: OrderRequest,
        reason: str,
        notes: list[str],
    ) -> None:
        """
        Log and record a rejection.  Always returns ``None``.

        Callers do ``return self._record_rejection(...)`` to make the
        control flow explicit.  The return type is intentionally ``None``
        so callers of ``evaluate()`` receive a valid ``Optional[ApprovedOrder]``.
        """
        full_reason = "|".join(notes + [f"rejected={reason}"])
        record = RejectionRecord(
            strategy_id=request.strategy_id,
            symbol=request.symbol,
            intent=request.intent.value,
            reason=full_reason,
        )
        self._rejection_log.append(record)
        logger.info(
            "pre_trade_gate_rejected",
            strategy_id=request.strategy_id,
            symbol=request.symbol,
            side=request.side.value,
            intent=request.intent.value,
            reason=full_reason,
        )
        return None