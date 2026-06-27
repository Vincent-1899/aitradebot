"""
EventBus — async pub/sub event bus for intraday trading bot inter-module
communication.

Design:
  - All inter-module communication is mediated through this bus.
    Modules never import from each other's internals — they publish events
    and subscribe to topics.
  - ``publish()`` is synchronous and non-blocking: it enqueues the event
    onto an ``asyncio.Queue``.  The calling coroutine is never suspended.
  - A single background ``asyncio.Task`` (``_dispatch_loop``) consumes the
    queue and dispatches to all registered handlers for each topic.
  - Handler dispatch is handler-agnostic:
      - If the handler is a coroutine function (``async def``), it is
        awaited directly: ``await handler(event)``.
      - If the handler is a plain synchronous function, it is called
        directly: ``handler(event)``.
    This allows Phase 3 feature engines (sync handlers for CPU-bound
    computation) and future Phase 4/5 modules (async handlers) to coexist
    without any convention conflict.
  - Handler exceptions are caught per-handler.  A failing handler does not
    stop dispatch to other subscribers on the same topic.
  - ``subscribe()`` and ``unsubscribe()`` are synchronous and safe to call
    before ``start()`` or while the dispatch loop is running.
  - The bus must be started (``await bus.start()``) before ``publish()``
    delivers events.  Calling ``publish()`` before ``start()`` enqueues
    events; they are dispatched once the loop starts.
  - ``await bus.stop()`` drains the queue, cancels the dispatch task, and
    waits for it to finish.

Thread safety:
  All operations must be called from the same event loop thread.
  The bus is not thread-safe.

Usage::

    bus = EventBus()
    await bus.start()

    def sync_handler(event: BarReadyEvent) -> None:
        ...

    async def async_handler(event: FeatureReadyEvent) -> None:
        ...

    bus.subscribe(Topic.RAW_BAR, sync_handler)
    bus.subscribe(Topic.FEATURE_READY, async_handler)

    bus.publish(Topic.RAW_BAR, bar_event)

    await bus.stop()
"""

from __future__ import annotations

import asyncio
import inspect
from collections import defaultdict
from typing import Any, Callable

import structlog

from intraday_bot.core.events import Topic

logger: structlog.BoundLogger = structlog.get_logger(__name__)

# Type alias for any callable that accepts a single event argument.
Handler = Callable[[Any], Any]


class EventBus:
    """
    Async pub/sub event bus.

    Attributes:
        _queue:      Bounded ``asyncio.Queue`` for event delivery.
                     Bounded to ``maxsize`` to apply backpressure if
                     producers outpace consumers.  A ``QueueFull``
                     exception from ``put_nowait`` is caught and logged
                     as a warning so the publishing call never raises.
        _handlers:   Maps ``Topic`` → list of registered handler callables.
        _task:       Background ``asyncio.Task`` running ``_dispatch_loop``.
        _running:    ``True`` while the dispatch loop is active.

    Args:
        maxsize: Maximum number of events that can queue before backpressure
            warnings are emitted.  ``0`` means unbounded (default).
    """

    def __init__(self, maxsize: int = 0) -> None:
        self._queue: asyncio.Queue = asyncio.Queue(maxsize=maxsize)
        self._handlers: dict[Topic, list[Handler]] = defaultdict(list)
        self._task: asyncio.Task | None = None
        self._running: bool = False
        self._maxsize = maxsize
        logger.info("event_bus_created", maxsize=maxsize)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        """
        Start the background dispatch loop.

        Safe to call multiple times — subsequent calls are no-ops if
        the loop is already running.
        """
        if self._running:
            logger.warning("event_bus_already_running")
            return
        self._running = True
        self._task = asyncio.create_task(
            self._dispatch_loop(), name="event_bus_dispatch"
        )
        # Register an exception observer so unhandled loop crashes are logged
        # rather than silently swallowed as task garbage.
        self._task.add_done_callback(self._on_task_done)
        logger.info("event_bus_started")

    async def stop(self) -> None:
        """
        Drain the queue and stop the dispatch loop.

        Publishes a sentinel ``None`` value to unblock the queue consumer,
        then waits for the task to finish.  Safe to call if ``start()``
        was never called.
        """
        if not self._running:
            return
        self._running = False
        # Unblock the queue consumer.
        await self._queue.put(None)
        if self._task is not None:
            try:
                await asyncio.wait_for(self._task, timeout=5.0)
            except asyncio.TimeoutError:
                logger.warning("event_bus_stop_timeout")
                self._task.cancel()
        logger.info("event_bus_stopped")

    # ------------------------------------------------------------------
    # Pub/sub interface
    # ------------------------------------------------------------------

    def publish(self, topic: Topic, event: Any) -> None:
        handlers = list(self._handlers.get(topic, []))

        for handler in handlers:
            try:
                if inspect.iscoroutinefunction(handler):
                    try:
                        loop = asyncio.get_running_loop()
                    except RuntimeError:
                        logger.warning(
                            "event_bus_async_handler_without_running_loop",
                            topic=topic.value,
                            event_type=type(event).__name__,
                            handler=getattr(handler, "__qualname__", repr(handler)),
                        )
                        continue

                    task = loop.create_task(handler(event))
                    task.add_done_callback(self._on_handler_task_done)
                else:
                    handler(event)
            except Exception:
                logger.exception(
                    "event_bus_handler_error",
                    topic=topic.value,
                    event_type=type(event).__name__,
                    handler=getattr(handler, "__qualname__", repr(handler)),
                )

    def _on_handler_task_done(self, task: asyncio.Task) -> None:
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            logger.exception(
                "event_bus_async_handler_error",
                exc_type=type(exc).__name__,
                exc=str(exc),
            )

    def subscribe(self, topic: Topic, handler: Handler) -> None:
        self._handlers[topic].append(handler)
        logger.debug(
            "event_bus_handler_subscribed",
            topic=topic.value,
            handler=getattr(handler, "__qualname__", repr(handler)),
            is_async=inspect.iscoroutinefunction(handler),
        )

    def unsubscribe(self, topic: Topic, handler: Handler) -> None:
        """
        Remove *handler* from *topic*.

        No-op if the handler was never registered.

        Args:
            topic:   ``Topic`` to unsubscribe from.
            handler: Previously registered callable.
        """
        handlers = self._handlers.get(topic, [])
        try:
            handlers.remove(handler)
            logger.debug(
                "event_bus_handler_unsubscribed",
                topic=topic.value,
                handler=getattr(handler, "__qualname__", repr(handler)),
            )
        except ValueError:
            pass

    def subscriber_count(self, topic: Topic) -> int:
        """Return the number of registered handlers for *topic*."""
        return len(self._handlers.get(topic, []))

    def queue_size(self) -> int:
        """Return the current number of events waiting in the queue."""
        return self._queue.qsize()

    # ------------------------------------------------------------------
    # Internal dispatch loop
    # ------------------------------------------------------------------

    async def _dispatch_loop(self) -> None:
        """
        Background task: dequeue events and dispatch to all subscribers.

        Runs until ``stop()`` enqueues the ``None`` sentinel or the task
        is cancelled.

        Handler dispatch is handler-agnostic:
          - ``async def`` handlers are awaited.
          - Plain sync handlers are called directly.

        A handler that raises an exception is logged and skipped; other
        subscribers on the same topic still receive the event.
        """
        logger.debug("event_bus_dispatch_loop_started")
        while True:
            item = await self._queue.get()

            # Sentinel — stop() was called.
            if item is None:
                self._queue.task_done()
                break

            topic, event = item
            handlers = self._handlers.get(topic, [])

            for handler in handlers:
                try:
                    if inspect.iscoroutinefunction(handler):
                        await handler(event)
                    else:
                        handler(event)
                except Exception:
                    logger.exception(
                        "event_bus_handler_error",
                        topic=topic.value,
                        event_type=type(event).__name__,
                        handler=getattr(handler, "__qualname__", repr(handler)),
                    )

            self._queue.task_done()

        logger.debug("event_bus_dispatch_loop_stopped")

    def _on_task_done(self, task: asyncio.Task) -> None:
        """
        Callback registered on the dispatch task via ``add_done_callback``.

        Logs unhandled exceptions from the dispatch loop so they are never
        silently swallowed as fire-and-forget task garbage.
        """
        if task.cancelled():
            logger.info("event_bus_dispatch_task_cancelled")
            return
        exc = task.exception()
        if exc is not None:
            logger.error(
                "event_bus_dispatch_task_crashed",
                exc_type=type(exc).__name__,
                exc=str(exc),
            )