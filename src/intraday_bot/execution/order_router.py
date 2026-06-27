"""
OrderRouter — abstract execution routing interface.

Defines the contract all broker adapters must implement.
``PaperBroker`` (Phase 9) and future live adapters (IBKR, Alpaca) are
drop-in implementations of this interface.

Design
──────
The router is intentionally thin.  It accepts ``ApprovedOrder`` objects
from the ``PreTradeGate``, generates ``ManagedOrder`` records via the
``OrderManager``, submits them to the broker backend, and publishes
lifecycle events on the ``EventBus``.

Callers never interact with the broker directly — always via the router.

Event publication responsibilities
───────────────────────────────────
  ``Topic.ORDER_SUBMITTED``  — published by ``OrderRouter.submit()`` after
                               the broker backend accepts the order.
  ``Topic.ORDER_FILLED``     — published by the concrete adapter
                               (``_submit_to_broker`` or its fill callback)
                               once the fill is confirmed.  The base class
                               does NOT publish ORDER_FILLED — this is
                               intentional so async live adapters can publish
                               fills from their callback threads.
  ``Topic.ORDER_CANCELLED``  — published by ``OrderRouter.cancel()`` after
                               the broker confirms the cancellation.

Routing contract
────────────────
  ``submit(approved)``              → ``str`` (order_id)
  ``cancel(order_id)``              → ``bool``
  ``cancel_all_for_symbol(symbol)`` → ``int``
  ``cancel_all()``                  → ``int``
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from intraday_bot.core.event_bus import EventBus
from intraday_bot.core.events import Topic
from intraday_bot.execution.order_manager import (
    ManagedOrder,
    OrderManager,
    OrderStatus,
)
from intraday_bot.risk.pre_trade_gate import ApprovedOrder


# ---------------------------------------------------------------------------
# Event dataclasses — defined before OrderRouter so method bodies can
# reference them without forward-reference issues.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OrderSubmittedEvent:
    """Published on ``Topic.ORDER_SUBMITTED`` after a successful submission."""
    order_id: str
    order: ManagedOrder
    submitted_at: float = field(default_factory=time.time)


@dataclass(frozen=True)
class OrderFilledEvent:
    """
    Published on ``Topic.ORDER_FILLED`` by the concrete broker adapter
    after a fill is confirmed.

    Note: the base ``OrderRouter`` does NOT publish this event.
    Concrete adapters (``PaperBroker``, future ``LiveBrokerAdapter``) are
    responsible for publishing it from ``_submit_to_broker`` (synchronous)
    or a fill callback (asynchronous live adapters).
    """
    order_id: str
    order: ManagedOrder
    fill_price: float
    fill_qty: float
    commission: float
    realised_pnl: float
    filled_at: float = field(default_factory=time.time)


@dataclass(frozen=True)
class OrderCancelledEvent:
    """Published on ``Topic.ORDER_CANCELLED`` after a cancellation."""
    order_id: str
    order: ManagedOrder
    cancelled_at: float = field(default_factory=time.time)


# ---------------------------------------------------------------------------
# Abstract OrderRouter
# ---------------------------------------------------------------------------


class OrderRouter(ABC):
    """
    Abstract base class for all broker execution adapters.

    Subclasses implement ``_submit_to_broker`` and ``_cancel_at_broker``.

    Args:
        event_bus:     Shared ``EventBus``.
        order_manager: Shared ``OrderManager`` instance.
    """

    def __init__(
        self,
        event_bus: EventBus,
        order_manager: OrderManager,
    ) -> None:
        self._bus = event_bus
        self._om = order_manager

    # ------------------------------------------------------------------
    # Public routing interface
    # ------------------------------------------------------------------

    def submit(self, approved: ApprovedOrder) -> str:
        """
        Submit an ``ApprovedOrder`` to the broker.

        Creates a ``ManagedOrder`` record, calls ``_submit_to_broker``,
        and publishes ``Topic.ORDER_SUBMITTED``.

        Note: ``Topic.ORDER_FILLED`` is published by the concrete adapter,
        not here.  For synchronous adapters (``PaperBroker``), the fill
        event is published inside ``_submit_to_broker`` or during the next
        ``process_bar()`` call.

        Args:
            approved: Risk-gate approved order from ``PreTradeGate``.

        Returns:
            ``order_id`` string assigned by the ``OrderManager``.

        Raises:
            RuntimeError: If the broker backend rejects the submission.
        """
        managed = self._om.create_order(approved)
        self._submit_to_broker(managed)
        self._bus.publish(
            Topic.ORDER_SUBMITTED,
            OrderSubmittedEvent(order_id=managed.order_id, order=managed),
        )
        return managed.order_id

    def cancel(self, order_id: str) -> bool:
        """
        Request cancellation of an open order.

        Args:
            order_id: Order identifier returned by ``submit()``.

        Returns:
            ``True`` if the cancel request was accepted.
            ``False`` if the order was already terminal or unknown.
        """
        managed = self._om.get_order(order_id)
        if managed is None:
            return False
        if managed.status not in (
            OrderStatus.PENDING,
            OrderStatus.PARTIALLY_FILLED,
        ):
            return False
        accepted = self._cancel_at_broker(managed)
        if accepted:
            self._om.mark_cancelled(order_id, reason="caller_requested")
            self._bus.publish(
                Topic.ORDER_CANCELLED,
                OrderCancelledEvent(order_id=order_id, order=managed),
            )
        return accepted

    def cancel_all_for_symbol(self, symbol: str) -> int:
        """
        Cancel all open orders for *symbol*.

        Returns:
            Count of cancel requests accepted.
        """
        count = 0
        for order in self._om.open_orders_for_symbol(symbol):
            if self.cancel(order.order_id):
                count += 1
        return count

    def cancel_all(self) -> int:
        """
        Cancel all currently open orders (e.g. called at session close).

        Returns:
            Count of cancel requests accepted.
        """
        count = 0
        for order in self._om.all_open_orders():
            if self.cancel(order.order_id):
                count += 1
        return count

    # ------------------------------------------------------------------
    # Abstract broker backend methods
    # ------------------------------------------------------------------

    @abstractmethod
    def _submit_to_broker(self, managed: ManagedOrder) -> None:
        """
        Submit *managed* to the actual broker backend.

        Synchronous adapters (``PaperBroker``):
            Queue the order for fill on the next bar; publish
            ``OrderFilledEvent`` from ``process_bar()`` when filled.

        Async live adapters (IBKR / Alpaca):
            Send the order to the broker API and return immediately.
            Fills arrive asynchronously in a broker callback — call
            ``self._om.mark_filled()``, ``self._fill_tracker.record_fill()``,
            and ``self._bus.publish(Topic.ORDER_FILLED, ...)`` from there.
        """
        ...

    @abstractmethod
    def _cancel_at_broker(self, managed: ManagedOrder) -> bool:
        """
        Send a cancellation request to the broker backend.

        Returns ``True`` if the cancel was accepted.
        """
        ...