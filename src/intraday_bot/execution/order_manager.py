"""
OrderManager — order lifecycle management.

Responsibilities
────────────────
- Accept OrderRequest objects from the pre-trade gate.
- Assign unique order IDs and create ManagedOrder instances.
- Receive FillRecord updates from the broker adapter.
- Update ManagedOrder state machine (PENDING → PARTIAL → FILLED / CANCELLED).
- Expose history() for reporting and performance attribution.
- Thread-safe for concurrent order submission and fill delivery.

Order state machine
───────────────────
  PENDING   → first submitted, no fills yet
  PARTIAL   → one or more fills received, qty_remaining > 0
  FILLED    → all requested qty filled (is_last_fill=True)
  CANCELLED → cancelled before full fill (may have partial fills)
  REJECTED  → rejected by broker (no fills)

ManagedOrder.avg_fill_price
───────────────────────────
Computed as a property from the fill records.  Not stored as a cached
field — always reflects the current fill history exactly.

ManagedOrder.fills
──────────────────
List of FillRecord objects in chronological order.  Each FillRecord
carries price, qty, commission, and timestamp.  PerformanceEngine uses
len(o.fills) for fill_count and the fill list for avg_fill_price.

Usage
─────
  om = OrderManager()
  managed = om.create_order(order_request)
  om.apply_fill(fill_record)
  all_orders = om.history()
"""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import structlog

from intraday_bot.core.events import OrderRequest, Side
from intraday_bot.strategies.base_strategy import TradeIntent

logger: structlog.BoundLogger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Enums and data models
# ---------------------------------------------------------------------------


class OrderStatus(Enum):
    """Order lifecycle state."""
    PENDING = "PENDING"
    PARTIAL = "PARTIAL"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"


@dataclass
class FillRecord:
    """
    A single fill event associated with a ManagedOrder.

    Attributes:
        fill_id:     Unique fill identifier.
        price:       Fill execution price.
        qty:         Filled quantity (positive).
        commission:  Commission charged for this fill.
        filled_at:   UTC Unix timestamp.
        is_last:     True if this fill completes the order.
    """
    fill_id: str
    price: float
    qty: float
    commission: float
    filled_at: float
    is_last: bool = False


@dataclass
class ManagedOrder:
    """
    Full lifecycle record for one order from creation to final fill/cancel.

    Attributes:
        order_id:       Unique order identifier (UUID4).
        symbol:         Ticker symbol.
        strategy_id:    Originating strategy identifier.
        side:           Side.BUY or Side.SELL.
        intent:         TradeIntent (ENTER/SCALE/REDUCE/EXIT).
        requested_qty:  Original requested quantity.
        order_type:     "MARKET" or "LIMIT".
        limit_price:    Limit price if order_type == "LIMIT".
        stop_price:     Stop trigger price if applicable.
        status:         Current OrderStatus.
        fills:          List of FillRecord in chronological order.
        filled_qty:     Total quantity filled so far (sum of fill qtys).
        total_commission: Total commission across all fills.
        created_at:     UTC Unix timestamp of order creation.
        updated_at:     UTC Unix timestamp of last state change.
    """

    order_id: str
    symbol: str
    strategy_id: str
    side: Side
    intent: TradeIntent
    requested_qty: float
    order_type: str
    limit_price: Optional[float]
    stop_price: Optional[float]
    status: OrderStatus
    fills: list[FillRecord] = field(default_factory=list)
    filled_qty: float = 0.0
    total_commission: float = 0.0
    created_at: float = 0.0
    updated_at: float = 0.0

    @property
    def avg_fill_price(self) -> float:
        """
        Weighted average fill price across all fill records.

        Returns 0.0 if no fills have been received yet.
        """
        total_qty = sum(f.qty for f in self.fills)
        if total_qty == 0.0:
            return 0.0
        return sum(f.price * f.qty for f in self.fills) / total_qty

    @property
    def qty_remaining(self) -> float:
        """Unfilled quantity remaining."""
        return max(0.0, self.requested_qty - self.filled_qty)

    @property
    def is_complete(self) -> bool:
        """True if the order is in a terminal state (FILLED, CANCELLED, REJECTED)."""
        return self.status in {
            OrderStatus.FILLED,
            OrderStatus.CANCELLED,
            OrderStatus.REJECTED,
        }


# ---------------------------------------------------------------------------
# OrderManager
# ---------------------------------------------------------------------------


class OrderManager:
    """
    Manages the full lifecycle of all orders submitted during a session.

    Thread-safe via threading.Lock.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._orders: dict[str, ManagedOrder] = {}
        logger.info("order_manager_created")

    # ------------------------------------------------------------------
    # Order creation
    # ------------------------------------------------------------------

    def create_order(self, request: OrderRequest, timestamp: float = 0.0) -> ManagedOrder:
        """
        Create and register a ManagedOrder from an OrderRequest.

        Args:
            request:   The approved OrderRequest from the pre-trade gate.
            timestamp: UTC Unix creation timestamp.  Uses 0.0 if not provided;
                       in practice the caller passes time.time() or the
                       BacktestClock value.

        Returns:
            The newly created ManagedOrder.
        """
        import time as _time
        ts = timestamp if timestamp > 0.0 else _time.time()

        order_id = str(uuid.uuid4())
        order = ManagedOrder(
            order_id=order_id,
            symbol=request.symbol,
            strategy_id=request.strategy_id or "unknown",
            side=request.side,
            intent=request.intent,
            requested_qty=request.qty,
            order_type=request.order_type,
            limit_price=request.limit_price,
            stop_price=request.stop_price,
            status=OrderStatus.PENDING,
            fills=[],
            filled_qty=0.0,
            total_commission=0.0,
            created_at=ts,
            updated_at=ts,
        )

        with self._lock:
            self._orders[order_id] = order

        logger.info(
            "order_manager_order_created",
            order_id=order_id,
            symbol=request.symbol,
            side=request.side.value,
            intent=request.intent.value,
            qty=request.qty,
            order_type=request.order_type,
        )
        return order

    # ------------------------------------------------------------------
    # Fill application
    # ------------------------------------------------------------------

    def apply_fill(
        self,
        order_id: str,
        fill_record: FillRecord,
    ) -> Optional[ManagedOrder]:
        """
        Apply a fill record to the managed order identified by order_id.

        Updates:
          - ManagedOrder.fills (appends fill_record)
          - ManagedOrder.filled_qty
          - ManagedOrder.total_commission
          - ManagedOrder.status → PARTIAL or FILLED
          - ManagedOrder.updated_at

        Args:
            order_id:    Target order identifier.
            fill_record: FillRecord from the broker adapter.

        Returns:
            Updated ManagedOrder, or None if order_id is unknown.
        """
        with self._lock:
            order = self._orders.get(order_id)
            if order is None:
                logger.warning(
                    "order_manager_fill_unknown_order",
                    order_id=order_id,
                    fill_id=fill_record.fill_id,
                )
                return None

            if order.is_complete:
                logger.warning(
                    "order_manager_fill_on_complete_order",
                    order_id=order_id,
                    status=order.status.value,
                    fill_id=fill_record.fill_id,
                )
                return order

            order.fills.append(fill_record)
            order.filled_qty += fill_record.qty
            order.total_commission += fill_record.commission
            order.updated_at = fill_record.filled_at

            if fill_record.is_last or order.filled_qty >= order.requested_qty:
                order.status = OrderStatus.FILLED
            else:
                order.status = OrderStatus.PARTIAL

            logger.debug(
                "order_manager_fill_applied",
                order_id=order_id,
                fill_id=fill_record.fill_id,
                filled_qty=order.filled_qty,
                requested_qty=order.requested_qty,
                status=order.status.value,
                avg_fill_price=order.avg_fill_price,
            )
            return order

    # ------------------------------------------------------------------
    # Cancellation
    # ------------------------------------------------------------------

    def cancel_order(self, order_id: str, timestamp: float = 0.0) -> bool:
        """
        Mark an order as CANCELLED.

        No-op if the order is already in a terminal state.

        Args:
            order_id:  Target order identifier.
            timestamp: UTC Unix timestamp of cancellation.

        Returns:
            True if the order was cancelled; False if not found or already terminal.
        """
        import time as _time
        ts = timestamp if timestamp > 0.0 else _time.time()

        with self._lock:
            order = self._orders.get(order_id)
            if order is None:
                logger.warning(
                    "order_manager_cancel_unknown_order", order_id=order_id
                )
                return False

            if order.is_complete:
                return False

            order.status = OrderStatus.CANCELLED
            order.updated_at = ts
            logger.info(
                "order_manager_order_cancelled",
                order_id=order_id,
                filled_qty=order.filled_qty,
                requested_qty=order.requested_qty,
            )
            return True

    def reject_order(self, order_id: str, timestamp: float = 0.0) -> bool:
        """
        Mark an order as REJECTED.

        Used by broker adapters when the exchange rejects submission.

        Args:
            order_id:  Target order identifier.
            timestamp: UTC Unix timestamp.

        Returns:
            True if marked rejected; False if not found or already terminal.
        """
        import time as _time
        ts = timestamp if timestamp > 0.0 else _time.time()

        with self._lock:
            order = self._orders.get(order_id)
            if order is None:
                return False
            if order.is_complete:
                return False
            order.status = OrderStatus.REJECTED
            order.updated_at = ts
            logger.info(
                "order_manager_order_rejected",
                order_id=order_id,
            )
            return True

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def get_order(self, order_id: str) -> Optional[ManagedOrder]:
        """Return the ManagedOrder for order_id, or None if not found."""
        with self._lock:
            return self._orders.get(order_id)

    def history(self) -> list[ManagedOrder]:
        """
        Return a snapshot of all ManagedOrder objects (open + closed).

        Returns:
            list[ManagedOrder] in insertion order.
        """
        with self._lock:
            return list(self._orders.values())

    def open_orders(self) -> list[ManagedOrder]:
        """
        Return all orders not yet in a terminal state.

        Returns:
            list[ManagedOrder] with status PENDING or PARTIAL.
        """
        with self._lock:
            return [
                o for o in self._orders.values()
                if not o.is_complete
            ]

    def reset(self) -> None:
        """
        Clear all order state.

        Use only for paper trading session resets or test teardown.
        Do NOT call between backtest sessions.
        """
        with self._lock:
            self._orders.clear()
        logger.info("order_manager_reset")

    # ------------------------------------------------------------------
    # Stats convenience
    # ------------------------------------------------------------------

    def summary(self) -> dict:
        """
        Return a lightweight summary of order counts by status.

        Useful for logging and dashboard display.
        """
        with self._lock:
            counts: dict[str, int] = {}
            for o in self._orders.values():
                key = o.status.value
                counts[key] = counts.get(key, 0) + 1
            return {
                "total_orders": len(self._orders),
                "by_status": counts,
            }