"""
DataNormalizer — stateless canonical transformation layer.

Converts raw payloads from broker adapters (Alpaca, IBKR, Binance, etc.)
into the canonical domain models defined in ``src/data/models.py`` and
``src/core/events.py``.

Responsibilities:
  - Symbol normalisation (uppercase, slash-separated crypto pairs).
  - Timezone normalisation — all output datetimes are UTC-aware.
  - Decimal coercion from strings and floats.
  - Basic sanity checks (positive price, non-negative volume).
  - Construction of ``Tick``, ``Quote``, and ``Bar`` domain objects.

This module is intentionally stateless.  Every method is a ``@staticmethod``
so the normalizer can be shared across multiple adapter instances without
any coupling or lock contention.

Resolution duration constants are defined in ``src.core.events`` alongside
the ``Resolution`` enum.  Import ``RESOLUTION_SECONDS`` from there — do not
redefine durations here.

Raises:
    DataNormalizationError: For any payload that cannot be coerced into a
        valid domain model (missing field, invalid price, naive timestamp, etc.).
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from typing import Any

import structlog

from intraday_bot.core.events import RESOLUTION_SECONDS, Resolution, Side
from intraday_bot.core.exceptions import DataNormalizationError
from intraday_bot.data.models import Bar, Quote, Tick

logger: structlog.BoundLogger = structlog.get_logger(__name__)


class DataNormalizer:
    """
    Stateless data normalisation utility.

    All methods are ``@staticmethod`` so callers can use them without
    instantiating the class, but an instance can also be passed as a
    dependency for easy mocking in tests.
    """

    # ------------------------------------------------------------------
    # Symbol normalisation
    # ------------------------------------------------------------------

    @staticmethod
    def normalize_symbol(raw: str) -> str:
        """
        Return a normalised ticker symbol.

        Rules:
          - Strip leading/trailing whitespace.
          - Uppercase.
          - Replace hyphens used as pair separators with ``"/"``
            (e.g. ``"BTC-USDT"`` → ``"BTC/USDT"``, ``"WEB3-USDT"`` → ``"WEB3/USDT"``).
          - Does **not** strip exchange prefixes (e.g. ``"NASDAQ:AAPL"``);
            callers are responsible for stripping venue prefixes before
            passing to this method.

        Args:
            raw: Raw symbol string from the broker payload.

        Returns:
            Normalised symbol string.

        Raises:
            DataNormalizationError: If *raw* is empty after stripping.

        Examples::

            DataNormalizer.normalize_symbol("aapl")        # → "AAPL"
            DataNormalizer.normalize_symbol("btc-usdt")    # → "BTC/USDT"
            DataNormalizer.normalize_symbol("WEB3-USDT")   # → "WEB3/USDT"
            DataNormalizer.normalize_symbol(" SPY ")       # → "SPY"
        """
        cleaned = raw.strip().upper()
        if not cleaned:
            raise DataNormalizationError(
                f"Cannot normalize empty symbol string: {raw!r}"
            )
        # Crypto pairs: replace broker-specific hyphen separator with slash.
        # Use isalnum() (not isalpha()) to support tokens like "WEB3", "USDT3L".
        if "/" not in cleaned and "-" in cleaned:
            parts = cleaned.split("-", maxsplit=1)
            if len(parts) == 2 and all(p.isalnum() for p in parts):
                cleaned = f"{parts[0]}/{parts[1]}"
        return cleaned

    # ------------------------------------------------------------------
    # Datetime normalisation
    # ------------------------------------------------------------------

    @staticmethod
    def to_utc(dt: datetime, label: str = "timestamp") -> datetime:
        """
        Return *dt* as a UTC-aware datetime.

        If *dt* is already UTC-aware, return it unchanged.
        If *dt* is naive, assume it represents UTC and attach ``timezone.utc``.

        Args:
            dt:    Input datetime (aware or naive).
            label: Field name for error messages.

        Returns:
            UTC-aware ``datetime``.
        """
        if dt.tzinfo is None:
            logger.debug(
                "normalizer_naive_datetime_assumed_utc",
                label=label,
                value=dt.isoformat(),
            )
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)

    # ------------------------------------------------------------------
    # Decimal coercion
    # ------------------------------------------------------------------

    @staticmethod
    def to_decimal(
        value: str | int | float | Decimal,
        label: str = "value",
        allow_zero: bool = False,
    ) -> Decimal:
        """
        Coerce *value* to a ``Decimal``.

        Args:
            value:      Input value; strings, ints, floats, and existing
                        ``Decimal`` instances are all accepted.
            label:      Field name used in error messages.
            allow_zero: If ``False`` (default), zero raises
                        ``DataNormalizationError``.

        Returns:
            ``Decimal`` representation of *value*.

        Raises:
            DataNormalizationError: If conversion fails or the value is NaN,
                infinite, negative, zero (when ``allow_zero=False``), or of
                an unconvertible type (e.g. ``None``).
        """
        try:
            if isinstance(value, float):
                if math.isnan(value) or math.isinf(value):
                    raise DataNormalizationError(
                        f"{label} is NaN or infinite: {value}"
                    )
                d = Decimal(str(value))
            else:
                d = Decimal(value)  # type: ignore[arg-type]
        except (InvalidOperation, TypeError) as exc:
            raise DataNormalizationError(
                f"Cannot convert {label}={value!r} (type={type(value).__name__}) "
                f"to Decimal: {exc}"
            ) from exc

        if d < Decimal("0"):
            raise DataNormalizationError(
                f"{label} must be non-negative; got {d}."
            )
        if not allow_zero and d == Decimal("0"):
            raise DataNormalizationError(
                f"{label} must be positive (non-zero); got {d}."
            )
        return d

    @staticmethod
    def to_optional_decimal(
        value: str | int | float | Decimal | None,
        label: str = "value",
        allow_zero: bool = True,
    ) -> Decimal | None:
        """
        Coerce *value* to ``Decimal | None``.

        Returns ``None`` if *value* is ``None`` or an empty string.
        Delegates to ``to_decimal`` otherwise.
        """
        if value is None or value == "":
            return None
        return DataNormalizer.to_decimal(value, label=label, allow_zero=allow_zero)

    # ------------------------------------------------------------------
    # Side coercion
    # ------------------------------------------------------------------

    @staticmethod
    def to_side(raw: str | None) -> Side | None:
        """
        Coerce a raw trade-side string to ``Side | None``.

        Accepted strings (case-insensitive):
          - ``"buy"``, ``"b"``, ``"1"`` → ``Side.LONG``
          - ``"sell"``, ``"s"``, ``"-1"`` → ``Side.SHORT``
          - ``None``, ``""``, ``"0"`` → ``None``

        Args:
            raw: Raw aggressor side string from the broker payload.

        Returns:
            ``Side`` enum value or ``None`` if the side is unknown.
        """
        if raw is None:
            return None
        mapping: dict[str, Side | None] = {
            "buy": Side.LONG,   "b": Side.LONG,  "1": Side.LONG,
            "sell": Side.SHORT, "s": Side.SHORT, "-1": Side.SHORT,
            "0": None,          "": None,
        }
        return mapping.get(str(raw).lower().strip())

    # ------------------------------------------------------------------
    # Domain model construction
    # ------------------------------------------------------------------

    @staticmethod
    def build_tick(
        raw: dict[str, Any],
        *,
        symbol_key: str = "symbol",
        price_key: str = "price",
        size_key: str = "size",
        timestamp_key: str = "timestamp",
        side_key: str | None = "side",
        exchange_key: str | None = "exchange",
        conditions_key: str | None = "conditions",
    ) -> Tick:
        """
        Construct a ``Tick`` from a raw broker payload dict.

        Args:
            raw:            Raw broker payload.
            symbol_key:     Key for the ticker symbol.
            price_key:      Key for the trade price.
            size_key:       Key for the trade size.
            timestamp_key:  Key for the trade timestamp.
            side_key:       Key for the aggressor side; skipped if ``None``.
            exchange_key:   Key for the venue; skipped if ``None``.
            conditions_key: Key for tape condition codes; skipped if ``None``.

        Returns:
            Canonical ``Tick`` domain model.

        Raises:
            DataNormalizationError: If a required field is missing or invalid.
        """
        try:
            symbol = DataNormalizer.normalize_symbol(raw[symbol_key])
            price = DataNormalizer.to_decimal(raw[price_key], label="tick.price")
            size = DataNormalizer.to_decimal(raw[size_key], label="tick.size")
            timestamp = DataNormalizer.to_utc(
                raw[timestamp_key], label="tick.timestamp"
            )
            side = DataNormalizer.to_side(
                raw.get(side_key) if side_key else None
            )
            exchange = raw.get(exchange_key) if exchange_key else None
            conditions = raw.get(conditions_key, []) if conditions_key else []

            return Tick(
                symbol=symbol,
                timestamp=timestamp,
                price=price,
                size=size,
                side=side,
                exchange=str(exchange) if exchange else None,
                conditions=list(conditions) if conditions else [],
            )
        except KeyError as exc:
            raise DataNormalizationError(
                f"Missing required field {exc} in raw tick payload: {raw}"
            ) from exc
        except DataNormalizationError:
            raise
        except Exception as exc:
            raise DataNormalizationError(
                f"Unexpected error normalising tick payload: {exc}"
            ) from exc

    @staticmethod
    def build_quote(
        raw: dict[str, Any],
        *,
        symbol_key: str = "symbol",
        bid_key: str = "bid_price",
        ask_key: str = "ask_price",
        bid_size_key: str = "bid_size",
        ask_size_key: str = "ask_size",
        timestamp_key: str = "timestamp",
        exchange_key: str | None = "exchange",
    ) -> Quote:
        """
        Construct a ``Quote`` from a raw broker payload dict.

        Args:
            raw:           Raw broker payload.
            symbol_key:    Key for the ticker symbol.
            bid_key:       Key for the best bid price.
            ask_key:       Key for the best ask price.
            bid_size_key:  Key for the bid quantity.
            ask_size_key:  Key for the ask quantity.
            timestamp_key: Key for the quote timestamp.
            exchange_key:  Key for the venue; skipped if ``None``.

        Returns:
            Canonical ``Quote`` domain model.

        Raises:
            DataNormalizationError: If a required field is missing or invalid.
        """
        try:
            symbol = DataNormalizer.normalize_symbol(raw[symbol_key])
            bid = DataNormalizer.to_decimal(raw[bid_key], label="quote.bid")
            ask = DataNormalizer.to_decimal(raw[ask_key], label="quote.ask")
            bid_size = DataNormalizer.to_decimal(
                raw[bid_size_key], label="quote.bid_size", allow_zero=True
            )
            ask_size = DataNormalizer.to_decimal(
                raw[ask_size_key], label="quote.ask_size", allow_zero=True
            )
            timestamp = DataNormalizer.to_utc(
                raw[timestamp_key], label="quote.timestamp"
            )
            exchange = raw.get(exchange_key) if exchange_key else None

            return Quote(
                symbol=symbol,
                timestamp=timestamp,
                bid=bid,
                ask=ask,
                bid_size=bid_size,
                ask_size=ask_size,
                exchange=str(exchange) if exchange else None,
            )
        except KeyError as exc:
            raise DataNormalizationError(
                f"Missing required field {exc} in raw quote payload: {raw}"
            ) from exc
        except DataNormalizationError:
            raise
        except Exception as exc:
            raise DataNormalizationError(
                f"Unexpected error normalising quote payload: {exc}"
            ) from exc

    @staticmethod
    def build_bar_from_raw(
        raw: dict[str, Any],
        resolution: Resolution,
        *,
        symbol_key: str = "symbol",
        open_key: str = "open",
        high_key: str = "high",
        low_key: str = "low",
        close_key: str = "close",
        volume_key: str = "volume",
        vwap_key: str | None = "vwap",
        trade_count_key: str | None = "trade_count",
        bar_open_key: str = "timestamp",
    ) -> Bar:
        """
        Construct a ``Bar`` from a raw broker OHLCV payload dict.

        Used by adapters that receive pre-aggregated bar data from the broker
        (e.g. Alpaca historical bars endpoint).  For tick-aggregated bars,
        use ``BarAggregator`` instead.

        Args:
            raw:              Raw broker payload.
            resolution:       Bar resolution enum value.
            symbol_key:       Key for the ticker symbol.
            open_key:         Key for the opening price.
            high_key:         Key for the high price.
            low_key:          Key for the low price.
            close_key:        Key for the closing price.
            volume_key:       Key for the total volume.
            vwap_key:         Key for the VWAP; skipped if ``None``.
            trade_count_key:  Key for the trade count; skipped if ``None``.
            bar_open_key:     Key for the bar open timestamp.

        Returns:
            Canonical ``Bar`` domain model.

        Raises:
            DataNormalizationError: If a required field is missing or invalid.
        """
        try:
            symbol = DataNormalizer.normalize_symbol(raw[symbol_key])
            bar_open = DataNormalizer.to_utc(
                raw[bar_open_key], label="bar.bar_open"
            )
            resolution_secs = RESOLUTION_SECONDS.get(resolution)
            if resolution_secs is None:
                raise DataNormalizationError(
                    f"Cannot compute bar_close for resolution {resolution!r}: "
                    f"duration unknown. Use BarAggregator for TICK resolution."
                )
            bar_close = bar_open + timedelta(seconds=resolution_secs)

            return Bar(
                symbol=symbol,
                resolution=resolution,
                bar_open=bar_open,
                bar_close=bar_close,
                open=DataNormalizer.to_decimal(raw[open_key], label="bar.open"),
                high=DataNormalizer.to_decimal(raw[high_key], label="bar.high"),
                low=DataNormalizer.to_decimal(raw[low_key], label="bar.low"),
                close=DataNormalizer.to_decimal(raw[close_key], label="bar.close"),
                volume=DataNormalizer.to_decimal(
                    raw[volume_key], label="bar.volume", allow_zero=True
                ),
                vwap=DataNormalizer.to_optional_decimal(
                    raw.get(vwap_key) if vwap_key else None, label="bar.vwap"
                ),
                trade_count=(
                    int(raw[trade_count_key])
                    if trade_count_key and raw.get(trade_count_key) is not None
                    else None
                ),
            )
        except KeyError as exc:
            raise DataNormalizationError(
                f"Missing required field {exc} in raw bar payload: {raw}"
            ) from exc
        except DataNormalizationError:
            raise
        except Exception as exc:
            raise DataNormalizationError(
                f"Unexpected error normalising bar payload: {exc}"
            ) from exc

    # ------------------------------------------------------------------
    # Resolution helpers
    # ------------------------------------------------------------------

    @staticmethod
    def resolution_seconds(resolution: Resolution) -> int:
        """
        Return the duration of *resolution* in seconds.

        Raises:
            DataNormalizationError: For ``Resolution.TICK`` which has no
                fixed duration.
        """
        seconds = RESOLUTION_SECONDS.get(resolution)
        if seconds is None:
            raise DataNormalizationError(
                f"Resolution {resolution!r} has no fixed duration in seconds."
            )
        return seconds