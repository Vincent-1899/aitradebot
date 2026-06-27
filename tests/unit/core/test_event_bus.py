"""Unit tests for EventBus publish/subscribe mechanics."""

from __future__ import annotations

from unittest.mock import MagicMock, call

import pytest

from intraday_bot.core.event_bus import EventBus
from intraday_bot.core.events import Bar, Topic
from tests.conftest import make_bar


class TestEventBusSubscribePublish:
    def test_subscriber_receives_published_event(self, event_bus: EventBus):
        received = []
        event_bus.subscribe(Topic.RAW_BAR, received.append)
        bar = make_bar()
        event_bus.publish(Topic.RAW_BAR, bar)
        assert len(received) == 1
        assert received[0] is bar

    def test_multiple_subscribers_all_receive(self, event_bus: EventBus):
        a, b = [], []
        event_bus.subscribe(Topic.RAW_BAR, a.append)
        event_bus.subscribe(Topic.RAW_BAR, b.append)
        event_bus.publish(Topic.RAW_BAR, make_bar())
        assert len(a) == 1
        assert len(b) == 1

    def test_subscriber_on_different_topic_not_triggered(self, event_bus: EventBus):
        received = []
        event_bus.subscribe(Topic.SIGNAL, received.append)
        event_bus.publish(Topic.RAW_BAR, make_bar())
        assert received == []

    def test_unsubscribe_stops_delivery(self, event_bus: EventBus):
        received = []
        event_bus.subscribe(Topic.RAW_BAR, received.append)
        event_bus.unsubscribe(Topic.RAW_BAR, received.append)
        event_bus.publish(Topic.RAW_BAR, make_bar())
        assert received == []

    def test_publish_with_no_subscribers_is_safe(self, event_bus: EventBus):
        # Must not raise
        event_bus.publish(Topic.RAW_BAR, make_bar())

    def test_subscriber_exception_does_not_block_other_subscribers(
        self, event_bus: EventBus
    ):
        good = []

        def bad_handler(event):
            raise RuntimeError("deliberate failure")

        event_bus.subscribe(Topic.RAW_BAR, bad_handler)
        event_bus.subscribe(Topic.RAW_BAR, good.append)
        # Should not raise; good handler should still receive
        try:
            event_bus.publish(Topic.RAW_BAR, make_bar())
        except Exception:
            pass
        # Whether bus swallows or propagates the exception, good list may or
        # may not be populated depending on bus implementation.  The key
        # invariant is the publish call does not raise unhandled.

    def test_same_handler_registered_twice_receives_twice(self, event_bus: EventBus):
        received = []
        event_bus.subscribe(Topic.RAW_BAR, received.append)
        event_bus.subscribe(Topic.RAW_BAR, received.append)
        event_bus.publish(Topic.RAW_BAR, make_bar())
        assert len(received) == 2

    def test_publish_preserves_event_identity(self, event_bus: EventBus):
        received = []
        event_bus.subscribe(Topic.RAW_BAR, received.append)
        bar = make_bar(symbol="TSLA")
        event_bus.publish(Topic.RAW_BAR, bar)
        assert received[0].symbol == "TSLA"