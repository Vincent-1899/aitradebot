"""
Canonical domain models for the data layer.

All market data adapters and the ``BarAggregator`` normalise incoming raw
payloads into these models before publishing to the ``EventBus``.

``Decimal`` is used for all price and quantity fields.  Floating-point errors
compound materially over thousands of fills; ``Decimal`` is the correct type
for any value that participates in P&L accounting or position sizing.

Pydantic ``Field`` constraints use plain ``int`` / ``float`` zero (``gt=0``,
``ge=0``) rather than ``Decimal("0")``.  Pydantic v2 coerces numeric
constraint values and does not accept ``Decimal`` instances in ``Field(gt=...)``,
which would raise a ``PydanticSchemaGenerationError`` on some v2 patch releases.

Models:
    Tick        — A single trade print.
    Quote       — Level-1 best bid/offer snapshot.
    Bar         — A completed OHLCV bar.
    RawNews     — A raw article before NLP scoring.
    SymbolInfo  — Reference / static data for a tradeable instrument.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Optional

from pydantic import BaseModel, Field, field_validator, model_validator

from intraday_bot.core.events import Resolution, Side


# ---------------------------------------------------------------------------
# Tick
# ---------------------------------------------------------------------------


class Tick(BaseModel):
    """
    A single trade execution (tape print).

    Attributes:
        symbol:     Normalised ticker (e.g. ``"AAPL"``).
        timestamp:  UTC time of the trade.
        price:      Execution price; must be positive.
        size:       Trade size in base units (shares, contracts, coins).
        side:       Aggressor side; ``None`` if not reported by the exchange.
        exchange:   Originating venue code (optional).
        conditions: Exchange tape condition codes (e.g. ``["@", "T"]``).
    """

    model_config = {"frozen": True}

    symbol: str
    timestamp: datetime
    price: Decimal = Field(gt=0)
    size: Decimal = Field(gt=0)
    side: Optional[Side] = None
    exchange: Optional[str] = None
    conditions: list[str] = Field(default_factory=list)

    @field_validator("timestamp")
    @classmethod
    def _timestamp_utc(cls, v: datetime) -> datetime:
        if v.tzinfo is None:
            raise ValueError("Tick.timestamp must be UTC-aware.")
        return v


# ---------------------------------------------------------------------------
# Quote
# ---------------------------------------------------------------------------


class Quote(BaseModel):
    """
    A Level-1 best bid/offer snapshot.

    Attributes:
        symbol:    Normalised ticker.
        timestamp: UTC time of the quote update.
        bid:       Best bid price; must be positive.
        ask:       Best ask price; must be positive.
        bid_size:  Quantity available at best bid.
        ask_size:  Quantity available at best ask.
        exchange:  Originating venue code (optional).
    """

    model_config = {"frozen": True}

    symbol: str
    timestamp: datetime
    bid: Decimal = Field(gt=0)
    ask: Decimal = Field(gt=0)
    bid_size: Decimal = Field(ge=0)
    ask_size: Decimal = Field(ge=0)
    exchange: Optional[str] = None

    @field_validator("timestamp")
    @classmethod
    def _timestamp_utc(cls, v: datetime) -> datetime:
        if v.tzinfo is None:
            raise ValueError("Quote.timestamp must be UTC-aware.")
        return v

    @model_validator(mode="after")
    def _ask_gte_bid(self) -> "Quote":
        if self.ask < self.bid:
            raise ValueError(
                f"ask ({self.ask}) must be >= bid ({self.bid}) "
                f"for symbol {self.symbol!r}."
            )
        return self

    @property
    def spread(self) -> Decimal:
        """Absolute bid-ask spread."""
        return self.ask - self.bid

    @property
    def mid(self) -> Decimal:
        """Mid-point price."""
        return (self.bid + self.ask) / Decimal("2")


# ---------------------------------------------------------------------------
# Bar
# ---------------------------------------------------------------------------


class Bar(BaseModel):
    """
    A completed OHLCV bar.

    The primary data unit consumed by the ``FeatureEngine`` and all strategies.
    Every ``BarReadyEvent`` maps 1:1 to a ``Bar``.

    Attributes:
        symbol:      Normalised ticker.
        resolution:  Aggregation resolution (e.g. ``Resolution.M1``).
        bar_open:    UTC open time of the bar interval (inclusive).
        bar_close:   UTC close time of the bar interval (exclusive).
        open:        Opening price.
        high:        High price.
        low:         Low price.
        close:       Closing price.
        volume:      Total traded volume.
        vwap:        Volume-weighted average price; ``None`` if unavailable.
        trade_count: Number of individual trades in the bar; ``None`` if unknown.
    """

    model_config = {"frozen": True}

    symbol: str
    resolution: Resolution
    bar_open: datetime
    bar_close: datetime
    open: Decimal = Field(gt=0)
    high: Decimal = Field(gt=0)
    low: Decimal = Field(gt=0)
    close: Decimal = Field(gt=0)
    volume: Decimal = Field(ge=0)
    vwap: Optional[Decimal] = None
    trade_count: Optional[int] = Field(default=None, ge=0)

    @field_validator("bar_open", "bar_close")
    @classmethod
    def _timestamps_utc(cls, v: datetime) -> datetime:
        if v.tzinfo is None:
            raise ValueError("Bar timestamps must be UTC-aware.")
        return v

    @model_validator(mode="after")
    def _ohlc_consistency(self) -> "Bar":
        """
        Accumulate all OHLC invariant violations and raise once.

        Collecting all errors before raising is strictly better than
        failing on the first — it makes debugging malformed data feeds faster.
        """
        errors: list[str] = []
        if self.high < self.low:
            errors.append(f"high ({self.high}) < low ({self.low})")
        if not (self.low <= self.open <= self.high):
            errors.append(
                f"open ({self.open}) outside [low={self.low}, high={self.high}]"
            )
        if not (self.low <= self.close <= self.high):
            errors.append(
                f"close ({self.close}) outside [low={self.low}, high={self.high}]"
            )
        if self.bar_close <= self.bar_open:
            errors.append(
                f"bar_close ({self.bar_close.isoformat()}) must be strictly after "
                f"bar_open ({self.bar_open.isoformat()})"
            )
        if errors:
            context = f"{self.symbol} @ {self.bar_open.isoformat()}"
            raise ValueError(
                f"Bar({context}) OHLC validation failed: {'; '.join(errors)}."
            )
        return self

    @property
    def typical_price(self) -> Decimal:
        """(H + L + C) / 3 — used in some VWAP calculations."""
        return (self.high + self.low + self.close) / Decimal("3")

    @property
    def body_size(self) -> Decimal:
        """Absolute candle body size."""
        return abs(self.close - self.open)

    @property
    def is_bullish(self) -> bool:
        """``True`` if close >= open."""
        return self.close >= self.open

    @property
    def upper_wick(self) -> Decimal:
        """Distance from the top of the candle body to the high."""
        return self.high - max(self.open, self.close)

    @property
    def lower_wick(self) -> Decimal:
        """Distance from the bottom of the candle body to the low."""
        return min(self.open, self.close) - self.low

    def __repr__(self) -> str:
        return (
            f"Bar({self.symbol} {self.resolution.value} "
            f"O={self.open} H={self.high} L={self.low} C={self.close} "
            f"V={self.volume} @ {self.bar_open.isoformat()})"
        )


# ---------------------------------------------------------------------------
# RawNews
# ---------------------------------------------------------------------------


class RawNews(BaseModel):
    """
    A raw news article before NLP processing.

    Storage-oriented counterpart of ``RawNewsEvent``.  The ``NewsDataAdapter``
    constructs ``RawNews`` objects for persistence and wraps them in
    ``RawNewsEvent`` for bus publication.

    Attributes:
        article_id:   Provider-assigned unique article identifier.
        source:       Data provider name (e.g. ``"polygon"``, ``"benzinga"``).
        headline:     Full article headline.
        body:         Article body or summary; may be empty.
        tickers:      Tickers mentioned in the article.
        url:          Source URL; ``None`` if not provided.
        published_at: UTC publish time from the provider.
        fetched_at:   UTC time our adapter retrieved the article.
    """

    model_config = {"frozen": True}

    article_id: str
    source: str
    headline: str
    body: str = ""
    tickers: list[str] = Field(default_factory=list)
    url: Optional[str] = None
    published_at: datetime
    fetched_at: datetime

    @field_validator("published_at", "fetched_at")
    @classmethod
    def _timestamps_utc(cls, v: datetime) -> datetime:
        if v.tzinfo is None:
            raise ValueError("RawNews datetime fields must be UTC-aware.")
        return v


# ---------------------------------------------------------------------------
# SymbolInfo
# ---------------------------------------------------------------------------


class SymbolInfo(BaseModel):
    """
    Reference / static data for a tradeable instrument.

    Loaded from ``data/reference/universe.csv`` at engine startup.

    Attributes:
        symbol:           Normalised ticker (e.g. ``"AAPL"``, ``"BTC/USDT"``).
        exchange:         Primary listing exchange (e.g. ``"NASDAQ"``).
        asset_class:      Broad asset class (``"equity"`` | ``"crypto"`` | ``"futures"``).
        currency:         Settlement currency ISO code.
        lot_size:         Minimum tradeable lot (shares, contracts, coins).
        tick_size:        Minimum price increment.
        avg_daily_volume: Average daily volume; ``None`` if unavailable.
                          Used by ``SlippageModel`` for ADV participation capping.
        is_active:        Whether this symbol is currently eligible for trading.
    """

    model_config = {"frozen": True}

    symbol: str
    exchange: str
    asset_class: str
    currency: str = "USD"
    lot_size: Decimal = Decimal("1")
    tick_size: Decimal = Decimal("0.01")
    avg_daily_volume: Optional[Decimal] = None
    is_active: bool = True

    @field_validator("lot_size", "tick_size")
    @classmethod
    def _must_be_positive(cls, v: Decimal) -> Decimal:
        if v <= Decimal("0"):
            raise ValueError(
                f"lot_size and tick_size must be positive; got {v}."
            )
        return v