"""
Domain exception hierarchy for the intraday trading bot.

All exceptions in this module are meant to be caught at module boundaries.
Lower-level exceptions (e.g. network I/O errors) are wrapped into these
domain exceptions before propagating upward.
"""


class TradingBotError(Exception):
    """Base class for all trading bot exceptions."""


# ---------------------------------------------------------------------------
# Data layer
# ---------------------------------------------------------------------------


class DataFeedError(TradingBotError):
    """Raised when a market or news data feed fails to connect or drops."""


class DataNormalizationError(TradingBotError):
    """Raised when a raw data payload cannot be normalized into a canonical model."""


class HistoricalDataError(TradingBotError):
    """Raised when historical data cannot be loaded or is malformed."""


# ---------------------------------------------------------------------------
# Feature layer
# ---------------------------------------------------------------------------


class FeatureComputationError(TradingBotError):
    """Raised when a technical or microstructure feature cannot be computed."""


class InsufficientDataError(TradingBotError):
    """
    Raised when a computation requires more bars than are currently available
    in the FeatureStore (e.g. warm-up period not yet satisfied).
    """


# ---------------------------------------------------------------------------
# Model / signal layer
# ---------------------------------------------------------------------------


class ModelLoadError(TradingBotError):
    """Raised when a model artifact cannot be loaded from the ModelRegistry."""


class ModelInferenceError(TradingBotError):
    """Raised when a model forward pass fails at runtime."""


class ModelNotFoundError(ModelLoadError):
    """Raised when no model exists for the requested (strategy, regime, version) key."""


# ---------------------------------------------------------------------------
# Risk layer
# ---------------------------------------------------------------------------


class RiskVetoError(TradingBotError):
    """
    Raised by the PreTradeRiskGate when an OrderRequest is rejected.

    Attributes:
        reason: Human-readable description of the veto cause.
        veto_source: Name of the risk component that triggered the veto.
    """

    def __init__(self, reason: str, veto_source: str) -> None:
        super().__init__(f"[{veto_source}] {reason}")
        self.reason = reason
        self.veto_source = veto_source


class SessionClosedError(RiskVetoError):
    """Raised by SessionGuard when an order is submitted outside trading hours."""

    def __init__(self, detail: str = "Session is closed or in flat-by-close window.") -> None:
        super().__init__(reason=detail, veto_source="SessionGuard")


class DrawdownLimitError(RiskVetoError):
    """Raised by DrawdownBreaker when the daily loss limit has been reached."""

    def __init__(self, current_drawdown: float, limit: float) -> None:
        super().__init__(
            reason=f"Daily drawdown {current_drawdown:.4f} exceeds limit {limit:.4f}.",
            veto_source="DrawdownBreaker",
        )


class PositionLimitError(RiskVetoError):
    """Raised when adding a position would breach per-asset or portfolio-level limits."""

    def __init__(self, detail: str) -> None:
        super().__init__(reason=detail, veto_source="PortfolioRiskManager")


class SentimentVetoError(RiskVetoError):
    """Raised when the SentimentThresholdGate blocks a trade due to conflicting sentiment."""

    def __init__(self, symbol: str, score: float, threshold: float) -> None:
        super().__init__(
            reason=(
                f"Sentiment score {score:.3f} for {symbol} conflicts with "
                f"trade direction (threshold={threshold:.3f})."
            ),
            veto_source="SentimentThresholdGate",
        )


# ---------------------------------------------------------------------------
# Execution layer
# ---------------------------------------------------------------------------


class BrokerRejectError(TradingBotError):
    """
    Raised when a broker API rejects an order submission.

    Attributes:
        order_id: Internal order identifier at time of rejection.
        broker_message: Raw rejection message from the broker.
    """

    def __init__(self, order_id: str, broker_message: str) -> None:
        super().__init__(f"Order {order_id!r} rejected by broker: {broker_message}")
        self.order_id = order_id
        self.broker_message = broker_message


class BrokerConnectionError(TradingBotError):
    """Raised when the broker adapter loses its connection and cannot reconnect."""


class OrderNotFoundError(TradingBotError):
    """Raised when an operation references an order ID that does not exist."""

    def __init__(self, order_id: str) -> None:
        super().__init__(f"Order {order_id!r} not found in OrderManager.")
        self.order_id = order_id


class DuplicateOrderError(TradingBotError):
    """Raised when an order with the same ID is submitted more than once."""

    def __init__(self, order_id: str) -> None:
        super().__init__(f"Order {order_id!r} already exists.")
        self.order_id = order_id


# ---------------------------------------------------------------------------
# Engine / orchestration layer
# ---------------------------------------------------------------------------


class EngineStartupError(TradingBotError):
    """Raised when the TradingEngine fails to initialize one or more components."""


class ConfigurationError(TradingBotError):
    """Raised when a required configuration key is missing or has an invalid value."""
# Canonical resolution durations in seconds.
# This is the single source of truth for all modules that need bar durations.
# Resolution.TICK is intentionally absent — ticks have no fixed duration.
RESOLUTION_SECONDS: dict["Resolution", int] = {
    Resolution.S1:  1,
    Resolution.M1:  60,
    Resolution.M5:  300,
    Resolution.M15: 900,
    Resolution.H1:  3_600,
}