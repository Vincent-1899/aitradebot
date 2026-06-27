"""Unit tests for OrderManager."""

from __future__ import annotations

import pytest

from intraday_bot.core.events import Side, TradeIntent
from intraday_bot.execution.order_manager import (
    FillRecord,
    ManagedOrder,
    OrderManager,
    OrderStatus,
)
from tests.conftest import BASE_TS, make_fill_record, make_order_request


class TestOrderManagerCreate:
    def test_create_returns_managed_order(self, order_manager):
        req = make_order_request()
        order = order_manager.create_order(req, timestamp=BASE_TS)
        assert isinstance(order, ManagedOrder)
        assert order.symbol == "AAPL"
        assert order.status == OrderStatus.PENDING
        assert order.filled_qty == pytest.approx(0.0)

    def test_order_id_is_unique(self, order_manager):
        ids = {
            order_manager.create_order(make_order_request(), BASE_TS).order_id
            for _ in range(10)
        }
        assert len(ids) == 10

    def test_order_registered_in_history(self, order_manager):
        req = make_order_request()
        order = order_manager.create_order(req, BASE_TS)
        history = order_manager.history()
        assert any(o.order_id == order.order_id for o in history)


class TestOrderManagerApplyFill:
    def test_fill_updates_filled_qty(self, order_manager):
        req = make_order_request(qty=100.0)
        order = order_manager.create_order(req, BASE_TS)
        fill = make_fill_record(qty=60.0, is_last=False)
        order_manager.apply_fill(order.order_id, fill)
        updated = order_manager.get_order(order.order_id)
        assert updated.filled_qty == pytest.approx(60.0)
        assert updated.status == OrderStatus.PARTIAL

    def test_last_fill_sets_filled_status(self, order_manager):
        req = make_order_request(qty=100.0)
        order = order_manager.create_order(req, BASE_TS)
        fill = make_fill_record(qty=100.0, is_last=True)
        order_manager.apply_fill(order.order_id, fill)
        updated = order_manager.get_order(order.order_id)
        assert updated.status == OrderStatus.FILLED

    def test_avg_fill_price_computed_correctly(self, order_manager):
        req = make_order_request(qty=200.0)
        order = order_manager.create_order(req, BASE_TS)
        order_manager.apply_fill(
            order.order_id, make_fill_record(price=150.0, qty=100.0, is_last=False)
        )
        order_manager.apply_fill(
            order.order_id, make_fill_record(price=152.0, qty=100.0, is_last=True)
        )
        updated = order_manager.get_order(order.order_id)
        assert updated.avg_fill_price == pytest.approx(151.0)

    def test_fill_on_unknown_order_returns_none(self, order_manager):
        fill = make_fill_record()
        result = order_manager.apply_fill("nonexistent-id", fill)
        assert result is None

    def test_fill_on_filled_order_ignored(self, order_manager):
        req = make_order_request(qty=100.0)
        order = order_manager.create_order(req, BASE_TS)
        order_manager.apply_fill(
            order.order_id, make_fill_record(qty=100.0, is_last=True)
        )
        result = order_manager.apply_fill(
            order.order_id, make_fill_record(qty=10.0)
        )
        updated = order_manager.get_order(order.order_id)
        assert updated.filled_qty == pytest.approx(100.0)


class TestOrderManagerCancel:
    def test_cancel_pending_order(self, order_manager):
        req = make_order_request()
        order = order_manager.create_order(req, BASE_TS)
        result = order_manager.cancel_order(order.order_id, BASE_TS)
        assert result is True
        assert order_manager.get_order(order.order_id).status == OrderStatus.CANCELLED

    def test_cancel_already_filled_returns_false(self, order_manager):
        req = make_order_request(qty=100.0)
        order = order_manager.create_order(req, BASE_TS)
        order_manager.apply_fill(
            order.order_id, make_fill_record(qty=100.0, is_last=True)
        )
        result = order_manager.cancel_order(order.order_id, BASE_TS)
        assert result is False

    def test_cancel_unknown_order_returns_false(self, order_manager):
        result = order_manager.cancel_order("ghost-id", BASE_TS)
        assert result is False


class TestManagedOrderProperties:
    def test_qty_remaining(self, order_manager):
        req = make_order_request(qty=100.0)
        order = order_manager.create_order(req, BASE_TS)
        order_manager.apply_fill(
            order.order_id, make_fill_record(qty=40.0, is_last=False)
        )
        assert order_manager.get_order(order.order_id).qty_remaining == pytest.approx(60.0)

    def test_is_complete_true_for_filled(self, order_manager):
        req = make_order_request(qty=100.0)
        order = order_manager.create_order(req, BASE_TS)
        order_manager.apply_fill(
            order.order_id, make_fill_record(qty=100.0, is_last=True)
        )
        assert order_manager.get_order(order.order_id).is_complete is True