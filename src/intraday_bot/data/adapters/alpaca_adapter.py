"""
Alpaca market data adapter for live and paper trading.

Uses ``alpaca-py`` (``alpaca.data.live.StockDataStream``) for real-time
WebSocket streaming of trades and quotes.

Authentication:
  - API key and secret must be passed via ``config["api_key"]`` and
    ``config["api_secret"]``.  NEVER embed credentials in code.
  - Inject secrets from environment variables in the caller.

Config keys:
    api_key (str):                     Required. Alpaca API key ID.
    api_secret (str):                  Required. Alpaca secret key.
    feed (str):                        ``"iex"`` | ``"sip"``.  Default ``"iex"``.
    reconnect_max_attempts (int):      Default 10.
    reconnect_backoff_base_seconds (float): Default 1.0.
    reconnect_backoff_max_seconds (float):  Default 60.0.
    reconnect_success_min_seconds (float):  Minimum uptime (seconds) for a run()
        session to be considered successful; resets attempt counter.  Default 30.0.
    subscribe_trades (bool):           Default ``True``.
    subscribe_quotes (bool):           Default ``True``.

Reconnect policy:
  - Exponential backoff, base → capped at max.
  - If a stream session runs for at least ``reconnect_success_min_seconds``,
    the attempt counter is reset to 0 so the system gets a full set of
    retries after a healthy run (e.g. daily market open → close → open cycle).
  - Shutdown via ``disconnect()`` sends ``CancelledError`` which exits cleanly.

Paper trading:
  - Works identically with Alpaca paper trading keys.  No code changes needed.

``stream()`` method:
  - This adapter uses the push/callback model exclusively.
  - ``BaseMarketAdapter.stream()`` raises ``NotImplementedError``; do not call it.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

import structlog

from intraday_bot.core.clock import TradingClock
from intraday_bot.core.event_bus import EventBus
from intraday_bot.core.events import QuoteEvent, TickEvent
from intraday_bot.core.exceptions import DataFeedError, DataNormalizationError
from intraday_bot.data.bar_aggregator import BarAggregatorRegistry
from intraday_bot.data.normalizer import DataNormalizer
from intraday_bot.data.adapters.base_market_adapter import BaseMarketAdapter

logger: structlog.BoundLogger = structlog.get_logger(__name__)

# ---------------------------------------------------------------------------
# Optional alpaca-py import guard
# ---------------------------------------------------------------------------

try:
    from alpaca.data.live import StockDataStream
    _ALPACA_AVAILABLE = True
except ImportError:
    _ALPACA_AVAILABLE = False
    logger.warning(
        "alpaca_py_not_installed",
        detail=(
            "alpaca-py is not installed.  AlpacaAdapter will raise on connect(). "
            "Install with: pip install 'alpaca-py>=0.20'"
        ),
    )


class AlpacaAdapter(BaseMarketAdapter):
    """
    Live and paper market data adapter for Alpaca.

    Args:
        event_bus:           Shared ``EventBus`` instance.
        aggregator_registry: Shared ``BarAggregatorRegistry`` instance.
        clock:               Shared ``TradingClock`` instance.
        config:              Config dict.  Must contain ``api_key`` and
            ``api_secret``.  See module docstring for all keys.
        normalizer:          Optional ``DataNormalizer`` override.

    Usage::

        adapter = AlpacaAdapter(
            event_bus=bus,
            aggregator_registry=registry,
            clock=LiveClock(),
            config={
                "api_key": os.environ["ALPACA_API_KEY"],
                "api_secret": os.environ["ALPACA_API_SECRET"],
                "feed": "sip",
            },
        )
        await adapter.connect()
        await adapter.subscribe(["AAPL", "TSLA", "SPY"])
        # Events flow through EventBus until disconnect.
        await adapter.disconnect()
    """

    def __init__(
        self,
        event_bus: EventBus,
        aggregator_registry: BarAggregatorRegistry,
        clock: TradingClock,
        config: dict[str, Any],
        normalizer: DataNormalizer | None = None,
    ) -> None:
        super().__init__(
            event_bus=event_bus,
            aggregator_registry=aggregator_registry,
            clock=clock,
            config=config,
            normalizer=normalizer,
        )
        self._stream: Any | None = None  # StockDataStream instance
        self._stream_task: asyncio.Task[None] | None = None

        # Fail fast — surface credential issues at construction time.
        if not config.get("api_key"):
            raise ValueError(
                "AlpacaAdapter config missing 'api_key'. "
                "Inject via environment variable ALPACA_API_KEY."
            )
        if not config.get("api_secret"):
            raise ValueError(
                "AlpacaAdapter config missing 'api_secret'. "
                "Inject via environment variable ALPACA_API_SECRET."
            )

    # ------------------------------------------------------------------
    # BaseMarketAdapter interface
    # ------------------------------------------------------------------

    async def connect(self) -> None:
        """
        Initialise the Alpaca ``StockDataStream``.

        The WebSocket connection is opened lazily when ``StockDataStream.run()``
        is awaited inside the stream task (started in ``subscribe()``).  This
        method validates the SDK is available and credentials are non-empty,
        then constructs the stream object.

        Raises:
            DataFeedError: If ``alpaca-py`` is not installed or stream
                construction fails.
        """
        if not _ALPACA_AVAILABLE:
            raise DataFeedError(
                "alpaca-py is not installed.  "
                "Install with: pip install 'alpaca-py>=0.20'"
            )

        api_key: str = self._config["api_key"]
        api_secret: str = self._config["api_secret"]
        feed: str = self._config.get("feed", "iex")

        logger.info(
            "alpaca_adapter_connecting",
            feed=feed,
            api_key_prefix=api_key[:4] + "***",
        )

        try:
            self._stream = StockDataStream(
                api_key=api_key,
                secret_key=api_secret,
                feed=feed,
            )
        except Exception as exc:
            raise DataFeedError(
                f"Failed to initialise Alpaca StockDataStream: {exc}"
            ) from exc

        self._connected = True
        logger.info("alpaca_adapter_connected", feed=feed)

    async def subscribe(self, symbols: list[str]) -> None:
        """
        Subscribe to trade and/or quote data for *symbols*.

        Normalises symbols, registers them with ``BarAggregatorRegistry``,
        registers Alpaca SDK handlers, then starts the stream task if not
        already running.

        A ``done_callback`` is attached to the stream task to log unobserved
        exceptions — fire-and-forget tasks with silent failures are not
        acceptable in production.

        Args:
            symbols: Raw ticker symbols (normalised to uppercase internally).

        Raises:
            DataFeedError: If not connected or handler registration fails.
        """
        if not self._connected or self._stream is None:
            raise DataFeedError(
                "AlpacaAdapter.subscribe() called before connect(). "
                "Call `await adapter.connect()` first."
            )

        normalised = [DataNormalizer.normalize_symbol(s) for s in symbols]
        new_symbols = [s for s in normalised if s not in self._subscribed_symbols]

        if not new_symbols:
            logger.debug("alpaca_adapter_subscribe_noop", symbols=normalised)
            return

        for symbol in new_symbols:
            self._registry.ensure_symbol(symbol)

        subscribe_trades: bool = self._config.get("subscribe_trades", True)
        subscribe_quotes: bool = self._config.get("subscribe_quotes", True)

        try:
            if subscribe_trades:
                self._stream.subscribe_trades(self._handle_trade, *new_symbols)
                logger.debug(
                    "alpaca_adapter_trade_subscription", symbols=new_symbols
                )
            if subscribe_quotes:
                self._stream.subscribe_quotes(self._handle_quote, *new_symbols)
                logger.debug(
                    "alpaca_adapter_quote_subscription", symbols=new_symbols
                )
        except Exception as exc:
            raise DataFeedError(
                f"Failed to register Alpaca handlers for {new_symbols}: {exc}"
            ) from exc

        self._subscribed_symbols.update(new_symbols)

        # Start the stream task once.  Subsequent subscribe() calls add handler
        # registrations to the already-running stream without restarting it.
        if self._stream_task is None or self._stream_task.done():
            self._stream_task = asyncio.create_task(
                self._run_stream_with_reconnect(),
                name=f"alpaca_stream_{id(self)}",
            )
            # Observe task exceptions — prevents silent failure on DataFeedError.
            self._stream_task.add_done_callback(self._on_stream_task_done)
            logger.info(
                "alpaca_adapter_stream_task_started", symbols=new_symbols
            )

    async def unsubscribe(self, symbols: list[str]) -> None:
        """
        Cancel subscriptions for *symbols* and remove them from the
        ``BarAggregatorRegistry``.

        Args:
            symbols: Raw ticker symbols to unsubscribe.
        """
        normalised = [DataNormalizer.normalize_symbol(s) for s in symbols]
        for symbol in normalised:
            self._subscribed_symbols.discard(symbol)
            self._registry.remove_symbol(symbol)

        if self._stream is None:
            return

        unsubscribe_fn_trades = getattr(self._stream, "unsubscribe_trades", None)
        unsubscribe_fn_quotes = getattr(self._stream, "unsubscribe_quotes", None)

        try:
            if unsubscribe_fn_trades and self._config.get("subscribe_trades", True):
                unsubscribe_fn_trades(*normalised)
            if unsubscribe_fn_quotes and self._config.get("subscribe_quotes", True):
                unsubscribe_fn_quotes(*normalised)
        except Exception as exc:
            logger.warning(
                "alpaca_adapter_unsubscribe_error",
                symbols=normalised,
                error=str(exc),
            )

        logger.info("alpaca_adapter_unsubscribed", symbols=normalised)

    async def disconnect(self) -> None:
        """
        Stop the stream task and close the WebSocket connection.

        Calls ``StockDataStream.stop()`` **before** cancelling the task so
        the SDK can send a clean close frame on the WebSocket.  Task
        cancellation is then used as a backstop if ``stop()`` does not cause
        ``run()`` to return promptly.

        Must not raise; all errors are logged and swallowed.
        """
        logger.info("alpaca_adapter_disconnecting")
        self._connected = False

        # Step 1: Ask the SDK to stop gracefully before cancelling the task.
        if self._stream is not None:
            try:
                stop_fn = getattr(self._stream, "stop", None)
                if stop_fn is not None:
                    stop_fn()
                    logger.debug("alpaca_adapter_stream_stop_called")
            except Exception as exc:
                logger.warning(
                    "alpaca_adapter_stream_stop_error", error=str(exc)
                )

        # Step 2: Cancel the asyncio task as a backstop.
        if self._stream_task is not None and not self._stream_task.done():
            self._stream_task.cancel()
            try:
                await self._stream_task
            except asyncio.CancelledError:
                pass
            except Exception as exc:
                logger.warning(
                    "alpaca_adapter_stream_task_cancel_error", error=str(exc)
                )

        self._stream = None
        self._stream_task = None
        logger.info("alpaca_adapter_disconnected")

    # ------------------------------------------------------------------
    # Reconnect loop
    # ------------------------------------------------------------------

    async def _run_stream_with_reconnect(self) -> None:
        """
        Run ``StockDataStream.run()`` with automatic exponential-backoff reconnect.

        Attempt counter reset policy:
          If ``run()`` stays alive for at least ``reconnect_success_min_seconds``
          (default 30s) before exiting, the attempt counter is reset to 0.
          This prevents a stream that ran successfully for hours from exhausting
          its retries after a single transient disconnection.

        Raises:
            DataFeedError: After exhausting all reconnect attempts.
        """
        max_attempts: int = self._config.get("reconnect_max_attempts", 10)
        backoff_base: float = self._config.get(
            "reconnect_backoff_base_seconds", 1.0
        )
        backoff_max: float = self._config.get(
            "reconnect_backoff_max_seconds", 60.0
        )
        success_min_seconds: float = self._config.get(
            "reconnect_success_min_seconds", 30.0
        )

        attempt = 0

        while True:
            run_start = time.monotonic()
            try:
                logger.info(
                    "alpaca_adapter_stream_starting",
                    attempt=attempt,
                    subscribed_symbols=sorted(self._subscribed_symbols),
                )
                await self._stream.run()  # type: ignore[union-attr]
                # run() returned cleanly — treat as a recoverable disconnect.
                logger.warning("alpaca_adapter_stream_ended_unexpectedly")

            except asyncio.CancelledError:
                # Deliberate shutdown from disconnect() — exit without retry.
                logger.info("alpaca_adapter_stream_cancelled")
                return

            except Exception as exc:
                logger.error(
                    "alpaca_adapter_stream_error",
                    attempt=attempt,
                    error=str(exc),
                    exc_info=True,
                )

            run_duration = time.monotonic() - run_start

            # Reset attempt counter if this session ran long enough.
            if run_duration >= success_min_seconds:
                logger.info(
                    "alpaca_adapter_stream_attempt_counter_reset",
                    run_duration_seconds=round(run_duration, 1),
                    previous_attempts=attempt,
                )
                attempt = 0
            else:
                attempt += 1

            if attempt >= max_attempts:
                self._connected = False
                raise DataFeedError(
                    f"AlpacaAdapter: stream disconnected and all {max_attempts} "
                    f"reconnect attempts exhausted."
                )

            sleep_seconds = min(backoff_base * (2 ** (attempt - 1)), backoff_max)
            logger.info(
                "alpaca_adapter_reconnect_waiting",
                attempt=attempt,
                sleep_seconds=sleep_seconds,
                max_attempts=max_attempts,
            )
            await asyncio.sleep(sleep_seconds)

            # Re-create the stream object before retrying — the alpaca-py
            # StockDataStream is not reusable after run() exits.
            await self._reconnect_stream()

    async def _reconnect_stream(self) -> None:
        """
        Re-create the ``StockDataStream`` instance and re-register all
        currently subscribed handlers.

        The alpaca-py ``StockDataStream`` cannot be reused after ``run()``
        exits, so a new instance is required for each reconnect attempt.
        """
        api_key: str = self._config["api_key"]
        api_secret: str = self._config["api_secret"]
        feed: str = self._config.get("feed", "iex")

        logger.info("alpaca_adapter_reconnecting", feed=feed)

        try:
            self._stream = StockDataStream(
                api_key=api_key,
                secret_key=api_secret,
                feed=feed,
            )
        except Exception as exc:
            raise DataFeedError(
                f"AlpacaAdapter: failed to re-create StockDataStream: {exc}"
            ) from exc

        symbols = list(self._subscribed_symbols)
        if symbols:
            subscribe_trades: bool = self._config.get("subscribe_trades", True)
            subscribe_quotes: bool = self._config.get("subscribe_quotes", True)
            if subscribe_trades:
                self._stream.subscribe_trades(self._handle_trade, *symbols)
            if subscribe_quotes:
                self._stream.subscribe_quotes(self._handle_quote, *symbols)

        logger.info(
            "alpaca_adapter_stream_recreated",
            symbols=sorted(symbols),
        )

    # ------------------------------------------------------------------
    # Task done callback — observe unhandled task exceptions
    # ------------------------------------------------------------------

    def _on_stream_task_done(self, task: asyncio.Task[None]) -> None:
        """
        ``add_done_callback`` handler for the stream task.

        Logs any unobserved exception from ``_run_stream_with_reconnect()``
        (e.g. ``DataFeedError`` after all retries are exhausted).  Without
        this callback, fire-and-forget task exceptions would be silently
        discarded by the event loop.

        Args:
            task: The completed stream task.
        """
        if task.cancelled():
            logger.info("alpaca_adapter_stream_task_done_cancelled")
            return
        exc = task.exception()
        if exc is not None:
            logger.critical(
                "alpaca_adapter_stream_task_fatal_error",
                error=str(exc),
                error_type=type(exc).__name__,
                exc_info=exc,
            )

    # ------------------------------------------------------------------
    # Alpaca SDK event handlers
    # ------------------------------------------------------------------

    async def _handle_trade(self, data: Any) -> None:
        """
        Alpaca trade handler — called by ``StockDataStream`` for each trade.

        Normalises the Alpaca ``Trade`` object into a ``TickEvent`` and
        publishes it.  Normalisation errors are logged and swallowed so a
        single bad payload does not crash the stream.

        Args:
            data: ``alpaca.data.models.Trade`` instance from the SDK.
        """
        try:
            tick = self._normalise_alpaca_trade(data)
            self._publish_tick(tick)
        except DataNormalizationError as exc:
            logger.warning(
                "alpaca_adapter_trade_normalisation_error",
                error=str(exc),
                raw=repr(data),
            )
        except Exception as exc:
            logger.error(
                "alpaca_adapter_trade_handler_unexpected_error",
                error=str(exc),
                raw=repr(data),
                exc_info=True,
            )

    async def _handle_quote(self, data: Any) -> None:
        """
        Alpaca quote handler — called by ``StockDataStream`` for each quote.

        Args:
            data: ``alpaca.data.models.Quote`` instance from the SDK.
        """
        try:
            quote = self._normalise_alpaca_quote(data)
            self._publish_quote(quote)
        except DataNormalizationError as exc:
            logger.warning(
                "alpaca_adapter_quote_normalisation_error",
                error=str(exc),
                raw=repr(data),
            )
        except Exception as exc:
            logger.error(
                "alpaca_adapter_quote_handler_unexpected_error",
                error=str(exc),
                raw=repr(data),
                exc_info=True,
            )

    # ------------------------------------------------------------------
    # Normalisation helpers — Alpaca-specific payload coercion
    # ------------------------------------------------------------------

    def _normalise_alpaca_trade(self, trade: Any) -> TickEvent:
        """
        Coerce an Alpaca ``Trade`` SDK object into a canonical ``TickEvent``.

        Alpaca ``Trade`` fields consumed:
          - ``trade.symbol``     — ticker
          - ``trade.price``      — execution price
          - ``trade.size``       — shares
          - ``trade.timestamp``  — UTC-aware datetime
          - ``trade.taker_side`` — aggressor side (optional; added in 0.19)
          - ``trade.exchange``   — venue code
          - ``trade.conditions`` — tape condition codes

        Args:
            trade: ``alpaca.data.models.Trade`` SDK instance.

        Returns:
            Canonical ``TickEvent``.

        Raises:
            DataNormalizationError: If any required field is missing or invalid.
        """
        try:
            symbol = DataNormalizer.normalize_symbol(str(trade.symbol))
            price = DataNormalizer.to_decimal(trade.price, label="trade.price")
            size = DataNormalizer.to_decimal(trade.size, label="trade.size")
            timestamp = DataNormalizer.to_utc(
                trade.timestamp, label="trade.timestamp"
            )
            raw_side = getattr(trade, "taker_side", None)
            side = DataNormalizer.to_side(raw_side)
            exchange = str(getattr(trade, "exchange", "") or "")

            return TickEvent(
                symbol=symbol,
                timestamp=timestamp,
                price=price,
                size=size,
                side=side,
                exchange=exchange or None,
                conditions=list(getattr(trade, "conditions", []) or []),
            )
        except DataNormalizationError:
            raise
        except AttributeError as exc:
            raise DataNormalizationError(
                f"Alpaca Trade object missing expected attribute: {exc}"
            ) from exc

    def _normalise_alpaca_quote(self, quote: Any) -> QuoteEvent:
        """
        Coerce an Alpaca ``Quote`` SDK object into a canonical ``QuoteEvent``.

        Alpaca ``Quote`` fields consumed:
          - ``quote.symbol``    — ticker
          - ``quote.bid_price`` — best bid
          - ``quote.ask_price`` — best ask
          - ``quote.bid_size``  — bid quantity
          - ``quote.ask_size``  — ask quantity
          - ``quote.timestamp`` — UTC-aware datetime

        Args:
            quote: ``alpaca.data.models.Quote`` SDK instance.

        Returns:
            Canonical ``QuoteEvent``.

        Raises:
            DataNormalizationError: If any required field is missing or invalid.
        """
        try:
            symbol = DataNormalizer.normalize_symbol(str(quote.symbol))
            bid = DataNormalizer.to_decimal(quote.bid_price, label="quote.bid_price")
            ask = DataNormalizer.to_decimal(quote.ask_price, label="quote.ask_price")
            bid_size = DataNormalizer.to_decimal(
                quote.bid_size, label="quote.bid_size", allow_zero=True
            )
            ask_size = DataNormalizer.to_decimal(
                quote.ask_size, label="quote.ask_size", allow_zero=True
            )
            timestamp = DataNormalizer.to_utc(
                quote.timestamp, label="quote.timestamp"
            )

            return QuoteEvent(
                symbol=symbol,
                timestamp=timestamp,
                bid=bid,
                ask=ask,
                bid_size=bid_size,
                ask_size=ask_size,
            )
        except DataNormalizationError:
            raise
        except AttributeError as exc:
            raise DataNormalizationError(
                f"Alpaca Quote object missing expected attribute: {exc}"
            ) from exc