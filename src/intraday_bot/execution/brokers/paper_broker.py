"""
PaperBroker — bar-based paper trading and backtest fill simulator.

Design
──────
``PaperBroker`` is a concrete ``OrderRouter`` that simulates fills using
OHLCV bar data.  It is the execution backend for both:

  1. Paper trading — live market data, no real orders sent to a broker.
  2. Backtesting  — historical bar replay via ``BacktestRunner``.

The same code path is used in both modes.

Fill timing modes
─────────────────
``fill_on_next_open=True`` (default, recommended):
  Orders are queued on submission and filled at the open of the next bar
  ± slippage.  Avoids lookahead bias — the strategy cannot see the fill
  price at signal time.

``fill_on_next_open=False`` (use with caution):
  Orders are filled at the current bar's close ± slippage when
  ``process_bar()`` is called.  This creates lookahead bias if the
  strategy observed the same bar's close to generate the signal.
  A ``logger.warning`` is emitted at construction time when this mode
  is selected so the risk is never silently introduced.

Full-close orders (``ApprovedOrder.is_full_close=True``):
  Fill quantity is resolved from ``FillTracker.get_position(symbol).qty``.
  The fill transitions the order to FILLED via ``is_last_fill=True``.

Call flow per bar
─────────────────
  1. Strategy → PreTradeGate → ApprovedOrder
  2. ``PaperBroker.submit(approved)`` → queues ManagedOrder
  3. ``PaperBroker.process_bar(symbol, bar)`` → fills queued orders
  4. OrderManager.mark_filled / FillTracker.record_fill / Portfolio.record_*
  5. ``OrderFilledEvent`` published on ``Topic.ORDER_FILLED``
"""

from __future__ import annotations

from typing import Optional

import structlog

from intraday_bot.core.event_bus import EventBus
from intraday_bot.core.events import Bar, Side, Topic
from intraday_bot.execution.fill_tracker import FillTracker
from intraday_bot.execution.order_manager import ManagedOrder, OrderManager
from intraday_bot.execution.order_router import (
    OrderFilledEvent,
    OrderRouter,
)
from intraday_bot.execution.slippage_model import (
    CommissionModel,
    CompositeSlippageModel,
    SlippageModel,
)
from intraday_bot.risk.portfolio_risk_manager import PortfolioRiskManager
from intraday_bot.risk.pre_trade_gate import ApprovedOrder
from intraday_bot.strategies.base_strategy import TradeIntent

logger: structlog.BoundLogger = structlog.get_logger(__name__)


class PaperBroker(OrderRouter):
    """
    Bar-based paper trading and backtest execution simulator.

    Args:
        event_bus:            Shared ``EventBus``.
        order_manager:        Shared ``OrderManager``.
        fill_tracker:         Shared ``FillTracker``.
        portfolio_manager:    Shared ``PortfolioRiskManager``.
        slippage_model:       ``SlippageModel`` instance.  Defaults to
                              ``CompositeSlippageModel``.
        commission_model:     ``CommissionModel`` instance.
        fill_on_next_open:    When ``True`` (default), fill at next bar open.
                              When ``False``, fill at current bar close.
                              A warning is logged when ``False`` is set —
                              this mode introduces lookahead bias in
                              backtests where the signal was generated from
                              the same bar's close.
        partial_fill_allowed: Cap fill qty by available bar volume.
        max_volume_pct:       Max fraction of bar volume per order fill.
    """

    def __init__(
        self,
        event_bus: EventBus,
        order_manager: OrderManager,
        fill_tracker: FillTracker,
        portfolio_manager: PortfolioRiskManager,
        slippage_model: Optional[SlippageModel] = None,
        commission_model: Optional[CommissionModel] = None,
        fill_on_next_open: bool = True,
        partial_fill_allowed: bool = True,
        max_volume_pct: float = 0.05,
    ) -> None:
        super().__init__(event_bus, order_manager)
        self._fill_tracker = fill_tracker
        self._portfolio = portfolio_manager
        self._slippage = slippage_model or CompositeSlippageModel()
        self._commission = commission_model or CommissionModel()
        self._fill_on_next_open = fill_on_next_open
        self._partial_fill = partial_fill_allowed
        self._max_vol_pct = max_volume_pct
        self._pending: dict[str, list[str]] = {}

        if not fill_on_next_open:
            logger.warning(
                "paper_broker_fill_on_close_mode_enabled",
                message=(
                    "fill_on_next_open=False: orders will be filled at the "
                    "current bar's close price. If the signal was generated "
                    "from the same bar's close, this introduces lookahead "
                    "bias. Only use this mode when the strategy explicitly "
                    "operates after bar close and fill price independence "
                    "is guaranteed."
                ),
            )

        logger.info(
            "paper_broker_created",
            fill_on_next_open=fill_on_next_open,
            partial_fill_allowed=partial_fill_allowed,
            max_volume_pct=max_volume_pct,
        )

    # ------------------------------------------------------------------
    # OrderRouter implementation
    # ------------------------------------------------------------------

    def _submit_to_broker(self, managed: ManagedOrder) -> None:
        """Queue the order for fill on the next ``process_bar()`` call."""
        symbol = managed.symbol
        if symbol not in self._pending:
            self._pending[symbol] = []
        self._pending[symbol].append(managed.order_id)
        logger.debug(
            "paper_broker_order_queued",
            order_id=managed.order_id,
            symbol=symbol,
            side=managed.side.value,
            intent=managed.intent.value,
            requested_qty=managed.requested_qty,
        )

    def _cancel_at_broker(self, managed: ManagedOrder) -> bool:
        """Remove the order from the pending queue."""
        symbol = managed.symbol
        pending = self._pending.get(symbol, [])
        if managed.order_id in pending:
            pending.remove(managed.order_id)
            return True
        return False

    # ------------------------------------------------------------------
    # Bar processing — core backtest / paper-trading tick
    # ------------------------------------------------------------------

    def process_bar(
        self,
        symbol: str,
        bar: Bar,
        spread: Optional[float] = None,
        adv: Optional[float] = None,
        daily_vol: Optional[float] = None,
    ) -> list[OrderFilledEvent]:
        """
        Process a new bar for *symbol*, filling all pending orders.

        Called by the backtesting loop or live paper-trading bar handler.

        Args:
            symbol:    Ticker.
            bar:       OHLCV ``Bar`` from Phase 1 ``src.core.events``.
            spread:    Optional bid-ask spread for slippage estimation.
            adv:       Optional average daily volume for impact model.
            daily_vol: Optional daily return volatility for impact model.

        Returns:
            List of ``OrderFilledEvent`` for each fill processed this bar.
        """
        pending_ids = self._pending.pop(symbol, [])
        if not pending_ids:
            return []

        base_fill_price = bar.open if self._fill_on_next_open else bar.close

        filled_events: list[OrderFilledEvent] = []

        for order_id in pending_ids:
            managed = self._om.get_order(order_id)
            if managed is None or managed.is_terminal:
                continue

            event = self._fill_order(
                managed=managed,
                bar=bar,
                base_fill_price=base_fill_price,
                spread=spread,
                adv=adv,
                daily_vol=daily_vol,
            )
            if event is not None:
                filled_events.append(event)
                self._bus.publish(Topic.ORDER_FILLED, event)
            else:
                # Re-queue if not filled (e.g. no position to close)
                if not managed.is_terminal:
                    self._pending.setdefault(symbol, []).append(order_id)

        return filled_events

    # ------------------------------------------------------------------
    # Internal fill logic
    # ------------------------------------------------------------------

    def _fill_order(
        self,
        managed: ManagedOrder,
        bar: Bar,
        base_fill_price: float,
        spread: Optional[float],
        adv: Optional[float],
        daily_vol: Optional[float],
    ) -> Optional[OrderFilledEvent]:
        """
        Attempt to fill a single managed order.

        Returns ``OrderFilledEvent`` on success, ``None`` if unfillable
        (e.g. full-close with no open position — already cancelled).
        """
        fill_qty, is_last = self._resolve_fill_qty(managed, bar)
        if fill_qty <= 0:
            return None

        # Slippage-adjusted price
        slippage_est = self._slippage.estimate(
            entry_price=base_fill_price,
            qty=fill_qty,
            side=managed.side,
            spread=spread,
            adv=adv,
            daily_vol=daily_vol,
        )
        fill_price = slippage_est.adjusted_price

        # Clamp to bar range (defensive: prevents fills outside observed range)
        fill_price = self._clamp_to_bar(fill_price, bar, managed.side)

        commission = self._commission.compute(fill_qty, fill_price)

        # Update OrderManager — pass is_last for full-close FILLED transition
        fill_record = self._om.mark_filled(
            order_id=managed.order_id,
            fill_qty=fill_qty,
            fill_price=fill_price,
            commission=commission,
            is_last_fill=is_last,
        )
        if fill_record is None:
            return None

        # Update FillTracker (also notifies DrawdownBreaker)
        fill_event_ft = self._fill_tracker.record_fill(
            fill_id=fill_record.fill_id,
            order_id=managed.order_id,
            strategy_id=managed.strategy_id,
            symbol=managed.symbol,
            side=managed.side,
            intent=managed.intent,
            qty=fill_qty,
            fill_price=fill_price,
            commission=commission,
        )

        # Update PortfolioRiskManager risk state
        if managed.intent in (TradeIntent.ENTER, TradeIntent.SCALE):
            self._portfolio.record_fill(
                symbol=managed.symbol,
                side=managed.side,
                qty=fill_qty,
                fill_price=fill_price,
            )
        else:
            self._portfolio.record_close(
                symbol=managed.symbol,
                qty=fill_qty,
                close_price=fill_price,
            )

        logger.info(
            "paper_broker_fill",
            order_id=managed.order_id,
            symbol=managed.symbol,
            side=managed.side.value,
            intent=managed.intent.value,
            fill_qty=fill_qty,
            fill_price=fill_price,
            slippage_bps=slippage_est.slippage_bps,
            commission=commission,
            realised_pnl=fill_event_ft.realised_pnl,
        )

        return OrderFilledEvent(
            order_id=managed.order_id,
            order=managed,
            fill_price=fill_price,
            fill_qty=fill_qty,
            commission=commission,
            realised_pnl=fill_event_ft.realised_pnl,
        )

    def _resolve_fill_qty(
        self,
        managed: ManagedOrder,
        bar: Bar,
    ) -> tuple[float, bool]:
        """
        Determine fill quantity and whether this is the last/terminal fill.

        Returns:
            ``(fill_qty, is_last_fill)``

            ``is_last_fill=True`` when this fill should transition the order
            to FILLED (always True for PaperBroker — atomic fills only).
            ``fill_qty=0`` signals the order cannot be filled (e.g. full-close
            with no open position; the order has been cancelled by this method).
        """
        if managed.is_full_close:
            pos = self._fill_tracker.get_position(managed.symbol)
            if pos is None or pos.qty <= 0:
                self._om.mark_cancelled(
                    managed.order_id,
                    reason="full_close_no_open_position",
                )
                return 0.0, False
            qty = pos.qty
        else:
            remaining = managed.remaining_qty
            if remaining is None or remaining <= 0:
                return 0.0, False
            qty = remaining

        if self._partial_fill and bar.volume > 0:
            max_fillable = bar.volume * self._max_vol_pct
            qty = min(qty, max_fillable)

        # PaperBroker always fills atomically — is_last_fill is always True
        return qty, True

    @staticmethod
    def _clamp_to_bar(price: float, bar: Bar, side: Side) -> float:
        """
        Clamp fill price within the bar's high-low range.

        Prevents slippage from producing fills at prices the market never
        reached during this bar.

          Buys:  clamped to bar.high (cannot fill above the bar's high)
          Sells: clamped to bar.low  (cannot fill below the bar's low)
        """
        if side == Side.LONG:
            return min(price, bar.high)
        return max(price, bar.low)

    # ------------------------------------------------------------------
    # State management
    # ------------------------------------------------------------------

    def pending_count(self, symbol: Optional[str] = None) -> int:
        """Return the count of pending (unprocessed) orders."""
        if symbol is not None:
            return len(self._pending.get(symbol, []))
        return sum(len(v) for v in self._pending.values())

    def reset(self) -> None:
        """Clear pending queue. Used between backtest runs."""
        self._pending.clear()
        logger.info("paper_broker_reset")